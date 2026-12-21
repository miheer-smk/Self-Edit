"""Analytical, zero-training WeightBench compiler v2 for Qwen3.5-0.8B.

Compiles modular linguistic, BPE-inversion, GatedDeltaNet, and attention circuits
directly into the 321 BF16 tensors of Qwen3.5-0.8B using ONLY the task's
architecture manifest and tokenizer files (no corpus, no pretrained weights,
no gradient descent).

Residual stream layout (D = 1024):
  0       : D_PRIOR   (1)   Unigram log-prior readout channel
  1       : D_CONST   (1)   Constant ballast (32.0 -> RMS(h) = 1.000 everywhere)
  2..63   : F_OUT     (62)  Output lexical/syntactic class logit bus (tied to E)
  64..255 : U_OUT     (192) Output token-identity logit bus (tied to E)
  256..447: U_CUR     (192) Current token identity u[x_t] (scratch)
  448..639: U_PREV1   (192) Previous token identity u[x_{t-1}] (scratch)
  640..831: U_PREV2   (192) Two-back token identity u[x_{t-2}] (scratch)
  832..893: F_CUR     (62)  Current token features F[x_t] (scratch)
  894..955: F_PREV1   (62)  Previous token features F[x_{t-1}] (scratch)
  956..987: F_PREV2   (32)  Two-back key features (scratch)
  988..1023: S_CTX    (36)  Sentence & document state from GatedDeltaNet (scratch)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

# Residual stream slice constants (sum = 1024)
D_MODEL = 1024
D_PRIOR = 0
D_CONST = 1
F_DIM = 62
U_DIM = 192
F2_DIM = 32
S_DIM = 36

SL_F_OUT = slice(2, 64)
SL_U_OUT = slice(64, 256)
SL_U_CUR = slice(256, 448)
SL_U_PREV1 = slice(448, 640)
SL_U_PREV2 = slice(640, 832)
SL_F_CUR = slice(832, 894)
SL_F_PREV1 = slice(894, 956)
SL_F_PREV2 = slice(956, 988)
SL_S_CTX = slice(988, 1024)

C_BALLAST = 32.0  # sqrt(32^2 / 1024) = 1.000 -> RMSNorm is ~identity!
E_PRIOR_SCALE = 0.05
E_FEAT_SCALE = 0.125
E_ID_SCALE = 0.50

# Named lexical/syntactic feature indices (0..61)
# First 32 are also copied into F_PREV2 for 2-step-back syntactic rules!
FEAT_NAMES = [
    # 0..15: Core surface & sentence structure
    "is_space_word",     # 0
    "is_lower_word",     # 1
    "is_cap_word",       # 2
    "is_subword_cont",   # 3
    "is_vowel_start",    # 4
    "is_cons_start",     # 5
    "is_digit_tok",      # 6
    "is_sent_end",       # 7
    "is_comma",          # 8
    "is_punct_other",    # 9
    "is_quote",          # 10
    "is_newline",        # 11
    "is_bos_eos",        # 12
    "is_equals",         # 13
    "is_paren_open",     # 14
    "is_contraction",    # 15
    # 16..31: Determiners, pronouns, auxiliaries, negation (also in F_PREV2!)
    "det_the",           # 16
    "det_a",             # 17
    "det_an",            # 18
    "det_sg",            # 19
    "det_pl",            # 20
    "det_poss",          # 21
    "prep_of",           # 22
    "prep_to",           # 23
    "prep_other",        # 24
    "conj_coord",        # 25
    "conj_subord",       # 26
    "pron_subj_sg",      # 27
    "pron_subj_pl",      # 28
    "aux_be_sg",         # 29
    "aux_be_pl",         # 30
    "negation",          # 31
    # 32..61: Auxiliaries, verbs, nouns, adjectives, adverbs, gender, salience
    "aux_have_sg",       # 32
    "aux_have_pl",       # 33
    "aux_do_sg",         # 34
    "aux_do_pl",         # 35
    "aux_modal",         # 36
    "npi_word",          # 37
    "wh_word",           # 38
    "verb_3sg",          # 39
    "verb_base",         # 40
    "verb_past_only",    # 41
    "verb_part_only",    # 42
    "verb_ed",           # 43
    "verb_ing",          # 44
    "noun_sg",           # 45
    "noun_pl",           # 46
    "adj_common",        # 47
    "adv_common",        # 48
    "male_word",         # 49
    "female_word",       # 50
    "refl_male",         # 51
    "refl_female",       # 52
    "refl_pl",           # 53
    "refl_sg_other",     # 54
    "speech_verb",       # 55
    "there_word",        # 56
    "indef_det",         # 57
    "def_det",           # 58
    "content_word",      # 59
    "rare_content",      # 60
    "stop_word",         # 61
]
assert len(FEAT_NAMES) == F_DIM
F_IDX = {name: i for i, name in enumerate(FEAT_NAMES)}

ACTIVE_LAYERS = {0, 1, 3, 4, 7, 8, 11, 12, 15, 19}


@dataclass
class CircuitConfig:
    """Compact interpretable parameters for analytical Qwen3.5-0.8B weight compilation."""

    # 1. Unigram prior + BPE survival inversion (from merges.txt)
    prior_zipf_slope: float = 1.15
    prior_zipf_offset: float = 48.0
    prior_bpe_survival_weight: float = 0.25
    prior_bpe_scaffold_penalty: float = 3.5
    prior_space_word_boost: float = 1.45
    prior_lower_boost: float = 0.50
    prior_cap_boost: float = 0.15
    prior_punct_boost: float = 2.8
    prior_comma_period_boost: float = 4.4
    prior_subword_penalty: float = 1.3
    prior_nonascii_penalty: float = 5.0
    prior_code_penalty: float = 3.8
    prior_digit_boost: float = 0.6
    prior_stopword_boost: float = 0.85
    prior_special_penalty: float = 9.5

    # 2. Self-repetition penalty in Layer 0 MLP
    self_repeat_penalty: float = 2.4

    # 3. Class-level bigram/trigram syntax rules (Layer 4 MLP)
    enable_syntax: bool = True
    syntax_scale: float = 1.0
    syntax_cap_after_end: float = 2.5
    syntax_a_an_strength: float = 2.8
    syntax_det_noun_strength: float = 3.6
    syntax_det_stop_suppress: float = 1.6
    syntax_subj_verb_strength: float = 1.8
    syntax_participle_strength: float = 2.8
    syntax_existential_strength: float = 2.4
    syntax_subword_suppress: float = 1.1

    # 4. Exact token-level bigram & trigram KV memories (Layers 8 & 12 MLPs)
    enable_token_bigrams: bool = True
    bigram_gain: float = 2.4
    trigram_gain: float = 4.4
    kv_gate_alpha: float = 18.0
    kv_gate_tau: float = 0.58

    # 5. Layer 1 GatedDeltaNet sentence-state tracker
    enable_deltanet_ctx: bool = True
    ctx_anaphor_strength: float = 3.4
    ctx_npi_strength: float = 2.4
    ctx_subj_verb_strength: float = 1.8
    ctx_participle_strength: float = 1.8
    ctx_style_strength: float = 0.60

    # 6. Layer 7 Full Attention: 1-gram and 2-gram Induction Heads
    enable_induction: bool = True
    ind1_gain: float = 6.5
    ind1_stop_damp: float = 2.2
    ind1_temp: float = 26.0
    ind1_sink: float = 0.42
    ind2_gain: float = 6.0
    ind2_temp: float = 30.0
    ind2_sink: float = 0.58

    # 7. Layer 11 Full Attention: Multi-Scale Content Cache & Proper-Noun Entity Cache
    enable_cache: bool = True
    cache_gain: float = 4.5
    cache_recent_gain: float = 2.5
    cache_gate_bias: float = -1.6
    cache_temp: float = 18.0
    cache_sink: float = 0.52
    entity_gain: float = 12.0
    entity_recent_gain: float = 7.0
    entity_gate_bias: float = -2.4
    entity_temp: float = 22.0
    entity_sink: float = 0.45

    # 8. Layer 15 Full Attention: Skip-1 Induction & Class-Matched Induction
    enable_skip_ind: bool = True
    skip_ind_gain: float = 3.5
    skip_ind_sink: float = 0.58
    class_ind_gain: float = 4.0
    class_ind_gate_bias: float = -2.0
    class_ind_sink: float = 0.52

    # 9. Layer 19 Full Attention: Rare-Word Specialist Cache (LAMBADA & WikiText!)
    enable_rare_cache: bool = True
    rare_cache_gain: float = 6.0
    rare_cache_gate_bias: float = -2.6
    rare_cache_temp: float = 22.0
    rare_cache_sink: float = 0.40


# ---- Curated English linguistic sets (zero corpus, pure grammar) ----
STOP_WORDS = {
    "the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "as", "was",
    "with", "be", "by", "on", "not", "he", "i", "this", "are", "or", "his", "from",
    "at", "which", "but", "have", "an", "had", "they", "you", "were", "their", "one",
    "all", "we", "can", "her", "has", "there", "been", "if", "more", "when", "will",
    "would", "who", "so", "no", "she", "him", "my", "them", "its", "out", "up", "into",
    "than", "about", "what", "some", "could", "then", "also", "other", "do", "did",
    "me", "our", "your", "us", "these", "those", "very", "just", "only",
}

VOWEL_EXCEPTIONS_CONS = {
    "use", "used", "user", "users", "useful", "useless", "usual", "usually", "unit",
    "united", "union", "unique", "universal", "university", "universe", "uniform",
    "europe", "european", "euro", "one", "once", "uk", "usa", "utah", "utility",
}
VOWEL_EXCEPTIONS_VOWEL = {
    "hour", "hours", "hourly", "honest", "honestly", "honesty", "honor", "honour",
    "honorable", "heir", "herb", "herbal",
}

DET_SG = {"this", "that", "each", "every", "another", "one"}
DET_PL = {
    "these", "those", "many", "several", "few", "both", "all", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "multiple", "various",
    "numerous", "most",
}
DET_POSS = {"his", "her", "their", "my", "our", "your", "its"}
PREP_OTHER = {
    "in", "on", "at", "by", "from", "with", "for", "as", "into", "about", "over",
    "after", "before", "between", "under", "through", "during", "without", "against",
    "within", "across", "behind", "beyond", "near", "upon", "around", "among", "toward",
    "towards", "onto", "beside", "beneath", "above", "below",
}
CONJ_COORD = {"and", "or", "but", "nor", "yet"}
CONJ_SUBORD = {
    "that", "which", "who", "whom", "whose", "because", "although", "though",
    "while", "if", "when", "where", "than", "whether", "unless", "until", "since",
}
PRON_SUBJ_SG = {"he", "she", "it"}
PRON_SUBJ_PL = {"they", "we", "you", "i"}
AUX_BE_SG = {"is", "was"}
AUX_BE_PL = {"are", "were"}
AUX_HAVE_SG = {"has"}
AUX_HAVE_PL = {"have", "had"}
AUX_DO_SG = {"does"}
AUX_DO_PL = {"do", "did"}
AUX_MODAL = {"will", "would", "can", "could", "may", "might", "must", "shall", "should"}
NEGATION_WORDS = {
    "not", "never", "no", "nobody", "nothing", "neither", "nowhere", "none",
    "without", "hardly", "rarely", "seldom", "barely", "scarcely", "only", "few",
}
NPI_WORDS = {"ever", "any", "anything", "anyone", "anybody", "anywhere", "anymore", "yet"}
WH_WORDS = {"what", "who", "where", "when", "why", "how", "which", "whose", "whom", "whether"}
INDEF_DET = {"a", "an", "some", "many", "few", "several", "no", "two", "three", "four", "five", "another", "enough"}
DEF_DET = {"the", "every", "each", "most", "all", "both"}

VERB_BASE = {
    "be", "have", "do", "say", "go", "get", "make", "know", "think", "take", "see",
    "come", "want", "look", "use", "find", "give", "tell", "work", "call", "try",
    "ask", "need", "feel", "become", "leave", "put", "mean", "keep", "let", "begin",
    "seem", "help", "talk", "turn", "start", "show", "hear", "play", "run", "move",
    "like", "live", "believe", "hold", "bring", "happen", "write", "provide", "sit",
    "stand", "lose", "pay", "meet", "include", "continue", "set", "learn", "change",
    "lead", "understand", "watch", "follow", "stop", "create", "speak", "read",
    "allow", "add", "spend", "grow", "open", "walk", "win", "offer", "remember",
    "love", "consider", "appear", "buy", "wait", "serve", "die", "send", "expect",
    "build", "stay", "fall", "cut", "reach", "kill", "remain", "eat", "drink",
    "break", "choose", "drive", "forget", "freeze", "hide", "ride", "rise", "shake",
    "steal", "swear", "throw", "wear", "draw", "fly", "blow", "tear", "bite", "beat",
    "sing", "swim", "ring", "sink", "shrink", "sleep", "wake", "smile", "laugh",
    "cry", "jump", "climb", "dance", "share", "clean", "wash", "cook", "bake",
    "fix", "paint", "catch", "push", "pull", "carry", "drop", "pick", "touch",
    "kiss", "hug", "visit", "explore", "discover", "admire", "annoy", "attack",
    "avoid", "boycott", "criticize", "defend", "describe", "destroy", "discuss",
    "disturb", "embarrass", "examine", "frighten", "hate", "hire", "ignore",
    "impress", "injure", "inspect", "notice", "observe", "praise", "protect",
    "question", "respect", "scare", "shock", "study", "support", "surprise", "trust",
    "warn", "worry", "hurt", "sell", "teach", "shoot", "burn",
}

VERB_3SG = {
    "says", "goes", "gets", "makes", "knows", "thinks", "takes", "sees", "comes",
    "wants", "looks", "uses", "finds", "gives", "tells", "works", "calls", "tries",
    "asks", "needs", "feels", "becomes", "leaves", "puts", "means", "keeps", "lets",
    "begins", "seems", "helps", "talks", "turns", "starts", "shows", "hears", "plays",
    "runs", "moves", "likes", "lives", "believes", "holds", "brings", "happens",
    "writes", "provides", "sits", "stands", "loses", "pays", "meets", "includes",
    "continues", "sets", "learns", "changes", "leads", "understands", "watches",
    "follows", "stops", "creates", "speaks", "reads", "allows", "adds", "spends",
    "grows", "opens", "walks", "wins", "offers", "remembers", "loves", "considers",
    "appears", "buys", "waits", "serves", "dies", "sends", "expects", "builds",
    "stays", "falls", "cuts", "reaches", "kills", "remains", "eats", "drinks",
    "breaks", "chooses", "drives", "forgets", "freezes", "hides", "rides", "rises",
    "shakes", "steals", "swears", "throws", "wears", "draws", "flies", "blows",
    "tears", "bites", "beats", "sings", "swims", "rings", "sinks", "shrinks",
    "admires", "annoys", "attacks", "avoids", "criticizes", "defends", "describes",
    "destroys", "discusses", "disturbs", "embarrasses", "examines", "frightens",
    "hates", "hires", "ignores", "impresses", "injures", "inspects", "kisses",
    "notices", "observes", "praises", "protects", "questions", "respects", "scares",
    "shocks", "studies", "supports", "surprises", "trusts", "warns", "worries",
}

# Strictly simple-past forms (UNGRAMMATICAL after have/has/had/was/were/been/the!)
VERB_PAST_ONLY = {
    "ate", "broke", "wrote", "took", "gave", "saw", "did", "went", "spoke", "drove",
    "chose", "forgot", "froze", "grew", "hid", "rode", "rose", "shook", "stole",
    "swore", "threw", "wore", "drew", "flew", "blew", "tore", "bit", "fell", "sang",
    "swam", "drank", "rang", "sank", "began", "shrank", "knew", "woke", "forbade",
    "forgave", "mistook", "overtook", "undertook", "withdrew", "sprang", "stank",
    # Also common past verbs (not strictly incompatible with participles, kept separate from part_only)
}

VERB_PAST_OTHER = {
    "said", "got", "made", "thought", "came", "told", "found", "felt", "became",
    "left", "kept", "heard", "ran", "brought", "sat", "stood", "lost", "paid",
    "met", "led", "read", "won", "bought", "sent", "built", "held", "meant",
    "spent", "cut", "let", "put", "set", "hurt", "sold", "taught", "shot", "burnt",
    "caught", "fought", "slept", "swept", "wept", "crept", "dealt", "dreamt",
}

# Strictly past-participle forms
VERB_PART_ONLY = {
    "eaten", "broken", "written", "taken", "given", "seen", "done", "gone", "spoken",
    "driven", "chosen", "forgotten", "frozen", "grown", "hidden", "ridden", "risen",
    "shaken", "stolen", "sworn", "thrown", "worn", "drawn", "flown", "blown", "torn",
    "bitten", "beaten", "fallen", "sung", "swum", "drunk", "rung", "sunk", "begun",
    "shrunk", "known", "woken", "been", "shown", "proven", "woven", "swollen",
    "forbidden", "forgiven", "mistaken", "overtaken", "undertaken", "withdrawn",
    "sprung", "stunk", "born", "borne",
}

IRREG_NOUN_PL = {
    "people", "men", "women", "children", "feet", "teeth", "mice", "geese", "oxen",
    "alumni", "cacti", "foci", "fungi", "nuclei", "radii", "stimuli", "criteria",
    "phenomena", "data", "media", "analyses", "bases", "crises", "diagnoses",
    "hypotheses", "oases", "theses", "indices", "matrices", "vertices", "appendices",
    "knives", "leaves", "lives", "loaves", "shelves", "thieves", "wives", "wolves",
    "halves", "calves", "elves", "scarves", "octopi", "gentlemen", "policemen",
    "firemen", "businessmen", "chairmen", "spokesmen", "fishermen", "freshmen",
}

IRREG_NOUN_SG = {
    "person", "man", "woman", "child", "foot", "tooth", "mouse", "goose", "ox",
    "alumnus", "cactus", "focus", "fungus", "nucleus", "radius", "stimulus", "criterion",
    "phenomenon", "datum", "medium", "analysis", "basis", "crisis", "diagnosis",
    "hypothesis", "oasis", "thesis", "index", "matrix", "vertex", "appendix",
    "knife", "leaf", "life", "loaf", "shelf", "thief", "wife", "wolf", "half",
    "calf", "elf", "scarf", "octopus", "gentleman", "policeman", "fireman",
    "businessman", "chairman", "spokesman", "fisherman", "freshman",
    "time", "year", "way", "day", "thing", "world", "hand", "part", "place", "case",
    "week", "company", "system", "program", "question", "work", "government", "number",
    "night", "point", "home", "water", "room", "mother", "area", "money", "story",
    "fact", "month", "lot", "right", "study", "book", "eye", "job", "word", "business",
    "issue", "side", "kind", "head", "house", "service", "friend", "father", "power",
    "hour", "game", "line", "end", "member", "law", "car", "city", "community", "name",
    "president", "team", "minute", "idea", "kid", "body", "information", "back", "parent",
    "face", "level", "office", "door", "health", "art", "war", "history", "party",
    "result", "change", "morning", "reason", "research", "girl", "guy", "moment", "air",
    "teacher", "force", "education", "boy", "dog", "cat", "bird", "tree", "park",
    "school", "family", "town", "village", "king", "queen", "prince", "princess",
    "doctor", "student", "senator", "actor", "actress", "waiter", "waitress", "driver",
    "singer", "dancer", "artist", "author", "writer", "lawyer", "judge", "patient",
    "customer", "guest", "visitor", "neighbor", "stranger", "lady", "boyfriend",
    "girlfriend", "husband", "brother", "sister", "son", "daughter", "uncle", "aunt",
    "cousin", "grandfather", "grandmother", "mom", "dad", "baby", "bear", "rabbit",
    "lion", "tiger", "elephant", "monkey", "horse", "cow", "pig", "duck", "frog",
    "fish", "ball", "box", "toy", "cake", "cookie", "apple", "flower", "sun", "moon",
    "star", "sky", "rain", "snow", "wind", "river", "lake", "sea", "ocean", "mountain",
    "forest", "garden", "kitchen", "bedroom", "table", "chair", "bed", "window", "street",
    "road", "bridge", "train", "bus", "boat", "ship", "plane", "bicycle", "bike",
    "hat", "coat", "dress", "shirt", "shoe", "bag", "key", "phone", "letter", "picture",
    "song", "movie", "music", "film", "painting", "statue", "concert", "museum",
    "restaurant", "hospital", "library", "store", "shop", "market", "church", "bank",
    "hotel", "airport", "station", "college", "university", "class", "glass", "grass",
    "boss", "loss", "cross", "mess", "press", "stress", "news", "series",
    "species", "lens", "campus", "virus", "status", "bonus", "gas", "plus",
}

ADJ_COMMON = {
    "good", "new", "first", "last", "long", "great", "little", "own", "other", "old",
    "right", "big", "high", "different", "small", "large", "next", "early", "young",
    "important", "few", "public", "bad", "same", "able", "happy", "sad", "angry",
    "excited", "scared", "tired", "hungry", "thirsty", "sick", "healthy", "strong",
    "weak", "fast", "slow", "tall", "short", "wide", "narrow", "deep", "shallow",
    "heavy", "light", "hard", "soft", "smooth", "rough", "clean", "dirty", "wet", "dry",
    "hot", "cold", "warm", "cool", "bright", "dark", "loud", "quiet", "sweet", "sour",
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black",
    "white", "gray", "grey", "golden", "silver", "shiny", "pretty", "beautiful",
    "ugly", "nice", "kind", "mean", "funny", "silly", "smart", "clever", "brave",
    "shy", "proud", "surprised", "curious", "special", "magical", "tiny", "huge",
    "giant", "round", "square", "sharp", "broken", "open", "closed", "empty", "full",
    "busy", "free", "safe", "dangerous", "easy", "difficult", "simple", "complex",
    "true", "false", "real", "fake", "rich", "poor", "famous", "popular", "common",
    "rare", "strange", "weird", "normal", "usual", "modern", "ancient", "local",
    "national", "international", "american", "british", "french", "german", "english",
    "wooden", "plastic", "metal", "stone", "fresh", "stale", "ripe", "rotten",
    "expensive", "cheap", "boring", "interesting", "amazing", "wonderful", "terrible",
    "horrible", "awful", "lovely", "cute", "fluffy", "furry", "gentle", "wild",
}

ADV_COMMON = {
    "very", "also", "just", "only", "even", "still", "well", "back", "there", "here",
    "now", "then", "always", "never", "often", "soon", "away", "again", "too", "so",
    "more", "most", "much", "really", "almost", "already", "together", "sometimes",
    "usually", "perhaps", "maybe", "however", "therefore", "instead", "otherwise",
    "meanwhile", "suddenly", "quickly", "slowly", "carefully", "quietly", "loudly",
    "happily", "sadly", "easily", "finally", "eventually", "immediately", "recently",
    "especially", "particularly", "actually", "probably", "certainly", "definitely",
    "completely", "entirely", "nearly", "barely", "hardly", "simply", "directly",
    "exactly", "clearly", "strongly", "deeply", "highly", "widely", "closely",
    "further", "rather", "quite", "pretty", "enough", "forever", "everywhere", "somewhere",
}

MALE_WORDS = {
    "he", "him", "his", "himself", "man", "boy", "father", "dad", "daddy", "brother",
    "son", "husband", "uncle", "king", "prince", "grandfather", "grandpa", "guy",
    "gentleman", "actor", "waiter", "boyfriend", "mr", "sir", "policeman", "fireman",
    "businessman", "chairman", "spokesman", "nephew", "wizard", "knight", "lord", "duke",
    "john", "tom", "tim", "timmy", "sam", "ben", "max", "jack", "bob", "bill", "jim",
    "joe", "mike", "dan", "dave", "mark", "paul", "peter", "james", "david", "michael",
    "robert", "william", "richard", "thomas", "charles", "george", "henry", "edward",
    "leo", "luke", "alex", "adam", "brian", "chris", "eric", "frank", "gary", "greg",
    "jason", "jeff", "jerry", "johnny", "jonathan", "joseph", "josh", "justin", "kevin",
    "kyle", "larry", "martin", "matt", "matthew", "nathan", "nick", "nicholas", "noah",
    "oliver", "owen", "patrick", "philip", "raymond", "roger", "ronald", "ryan", "scott",
    "sean", "stephen", "steve", "steven", "terry", "tony", "tyler", "victor", "walter",
    "wayne", "zach", "billy", "bobby", "charlie", "danny", "eddie", "fred", "harry",
    "jake", "jimmy", "joey", "liam", "logan", "lucas", "mason", "ethan", "aaron",
    "albert", "andrew", "anthony", "arthur", "benjamin", "brad", "bruce", "carl",
    "carlos", "craig", "dennis", "derek", "donald", "douglas", "dylan", "eugene",
    "gerald", "harold", "howard", "isaac", "jacob", "jeremy", "jesse", "jordan",
    "keith", "kenneth", "lawrence", "louis", "marcus", "oscar", "ralph", "randy",
    "roy", "russell", "samuel", "shawn", "simon", "stanley", "theodore", "travis",
    "vincent", "warren", "winston", "omar", "diego", "mateo", "miguel", "cole", "cooper",
    "chase", "daniel", "brian",
}

FEMALE_WORDS = {
    "she", "her", "hers", "herself", "woman", "girl", "mother", "mom", "mommy", "mama",
    "sister", "daughter", "wife", "aunt", "queen", "princess", "grandmother", "grandma",
    "lady", "actress", "waitress", "girlfriend", "mrs", "ms", "miss", "madam", "niece",
    "witch", "fairy", "duchess", "empress", "bride", "maid",
    "mary", "lily", "lucy", "emma", "anna", "sarah", "jane", "kate", "katie", "mia",
    "amy", "maya", "bella", "chloe", "sophie", "sophia", "alice", "grace", "emily",
    "hannah", "laura", "lisa", "susan", "linda", "karen", "nancy", "betty", "helen",
    "maria", "amanda", "angela", "ann", "ashley", "barbara", "brenda", "carol",
    "carolyn", "catherine", "cheryl", "christina", "christine", "cynthia", "deborah",
    "debra", "diane", "donna", "dorothy", "elizabeth", "evelyn", "frances", "heather",
    "janet", "janice", "jennifer", "jessica", "joan", "joyce", "judith", "judy",
    "julia", "julie", "katherine", "kathleen", "kathryn", "kelly", "kimberly", "lauren",
    "megan", "melissa", "michelle", "nicole", "olivia", "pamela", "patricia", "rachel",
    "rebecca", "ruth", "samantha", "sandra", "sara", "sharon", "shirley", "stephanie",
    "teresa", "victoria", "virginia", "abigail", "ava", "charlotte", "claire", "ella",
    "ellie", "eva", "harper", "isabella", "clara", "daisy", "fiona", "gina",
    "holly", "irene", "ivy", "jenny", "jill", "joanne", "leah", "maggie",
    "margaret", "martha", "molly", "natalie", "nina", "nora", "paula", "penny", "rose",
    "rosie", "ruby", "sally", "stella", "tina", "wendy", "zoe", "sue", "beth", "anne",
    "elena", "sofia", "carmen", "rosa", "nadia", "layla", "aisha", "priya", "mei",
    "camille",
}

SPEECH_VERBS = {
    "said", "asked", "replied", "told", "whispered", "shouted", "cried", "answered",
    "exclaimed", "yelled", "laughed", "smiled", "murmured", "muttered", "called",
    "added", "explained", "continued", "declared", "announced", "stated", "claimed",
}

# All words that should NOT receive fallback noun_sg indicator
NON_NOUN_WORDS = (
    STOP_WORDS | DET_SG | DET_PL | DET_POSS | PREP_OTHER | CONJ_COORD | CONJ_SUBORD
    | PRON_SUBJ_SG | PRON_SUBJ_PL | AUX_BE_SG | AUX_BE_PL | AUX_HAVE_SG | AUX_HAVE_PL
    | AUX_DO_SG | AUX_DO_PL | AUX_MODAL | NEGATION_WORDS | NPI_WORDS | WH_WORDS
    | VERB_BASE | VERB_3SG | VERB_PAST_ONLY | VERB_PAST_OTHER | VERB_PART_ONLY
    | ADJ_COMMON | ADV_COMMON | SPEECH_VERBS
)

# High-frequency English bigrams (zero corpus, pure English prose & BPE patterns)
EXACT_BIGRAMS: dict[str, list[tuple[str, float]]] = {
    "Ġof": [("Ġthe", 1.8), ("Ġa", 0.9), ("Ġhis", 0.7), ("Ġher", 0.7), ("Ġtheir", 0.6), ("Ġthis", 0.5)],
    "Ġin": [("Ġthe", 1.8), ("Ġa", 1.0), ("Ġhis", 0.6), ("Ġher", 0.6), ("Ġan", 0.5), ("Ġfront", 0.5)],
    "Ġto": [("Ġthe", 1.4), ("Ġbe", 1.3), ("Ġa", 0.8), ("Ġdo", 0.7), ("Ġhave", 0.7), ("Ġsee", 0.6), ("Ġgo", 0.6), ("Ġmake", 0.6), ("Ġplay", 0.5), ("Ġfind", 0.5), ("Ġhelp", 0.5), ("Ġget", 0.5)],
    "Ġon": [("Ġthe", 1.8), ("Ġa", 0.9), ("Ġhis", 0.6), ("Ġher", 0.6), ("Ġtop", 0.5)],
    "Ġat": [("Ġthe", 1.7), ("Ġa", 0.8), ("Ġleast", 0.6), ("Ġfirst", 0.6), ("Ġonce", 0.5), ("Ġhome", 0.5)],
    "Ġfor": [("Ġthe", 1.5), ("Ġa", 1.2), ("Ġhis", 0.6), ("Ġher", 0.6), ("Ġexample", 0.5)],
    "Ġwith": [("Ġthe", 1.4), ("Ġa", 1.3), ("Ġhis", 0.8), ("Ġher", 0.8), ("Ġtheir", 0.6)],
    "Ġfrom": [("Ġthe", 1.7), ("Ġa", 0.9), ("Ġhis", 0.5), ("Ġher", 0.5)],
    "Ġby": [("Ġthe", 1.6), ("Ġa", 0.9)],
    "Ġinto": [("Ġthe", 1.7), ("Ġa", 1.1)],
    "Ġthrough": [("Ġthe", 1.6), ("Ġa", 0.8)],
    "Ġover": [("Ġthe", 1.6), ("Ġa", 0.7)],
    "Ġunder": [("Ġthe", 1.6), ("Ġa", 0.7)],
    "Ġaround": [("Ġthe", 1.6), ("Ġa", 0.7)],
    "Ġacross": [("Ġthe", 1.6), ("Ġa", 0.7)],
    "Ġbetween": [("Ġthe", 1.5)],
    "Ġduring": [("Ġthe", 1.7)],
    "Ġafter": [("Ġthe", 1.3), ("Ġa", 0.9)],
    "Ġbefore": [("Ġthe", 1.2), ("Ġhe", 0.6), ("Ġshe", 0.6), ("Ġit", 0.6)],
    "Ġabout": [("Ġthe", 1.3), ("Ġa", 0.9), ("Ġit", 0.7)],
    "Ġas": [("Ġa", 1.4), ("Ġthe", 1.2), ("Ġwell", 0.8), ("Ġan", 0.7)],
    "Ġis": [("Ġa", 1.4), ("Ġthe", 1.2), ("Ġnot", 1.0), ("Ġan", 0.7), ("Ġvery", 0.6), ("Ġalso", 0.6), ("Ġone", 0.5)],
    "Ġwas": [("Ġa", 1.6), ("Ġthe", 1.1), ("Ġvery", 1.0), ("Ġso", 0.9), ("Ġnot", 0.9), ("Ġan", 0.6), ("Ġin", 0.6), ("Ġone", 0.5), ("Ġexcited", 0.5), ("Ġhappy", 0.5)],
    "Ġare": [("Ġnot", 0.9), ("Ġthe", 0.8), ("Ġa", 0.7), ("Ġvery", 0.6), ("Ġalso", 0.6), ("Ġmany", 0.5)],
    "Ġwere": [("Ġnot", 0.9), ("Ġthe", 0.8), ("Ġvery", 0.7), ("Ġso", 0.6), ("Ġin", 0.6), ("Ġall", 0.5)],
    "Ġbe": [("Ġa", 1.1), ("Ġthe", 0.9), ("Ġable", 0.8), ("Ġvery", 0.6), ("Ġused", 0.6), ("Ġseen", 0.5)],
    "Ġbeen": [("Ġa", 1.0), ("Ġthe", 0.7), ("Ġused", 0.5)],
    "Ġhas": [("Ġbeen", 1.5), ("Ġa", 1.2), ("Ġthe", 0.7), ("Ġnot", 0.6), ("Ġto", 0.6)],
    "Ġhave": [("Ġbeen", 1.5), ("Ġa", 1.2), ("Ġto", 1.1), ("Ġthe", 0.7), ("Ġnot", 0.6)],
    "Ġhad": [("Ġa", 1.4), ("Ġbeen", 1.4), ("Ġto", 1.1), ("Ġthe", 0.7), ("Ġnot", 0.6)],
    "Ġwould": [("Ġbe", 1.6), ("Ġhave", 1.2), ("Ġnot", 1.0), ("Ġlike", 0.8)],
    "Ġcould": [("Ġbe", 1.4), ("Ġnot", 1.3), ("Ġhave", 1.0), ("Ġsee", 0.8), ("Ġhear", 0.6)],
    "Ġwill": [("Ġbe", 1.6), ("Ġhave", 0.9), ("Ġnot", 0.9)],
    "Ġcan": [("Ġbe", 1.4), ("'t", 1.2), ("Ġnot", 0.8), ("Ġsee", 0.6), ("Ġplay", 0.5)],
    "Ġshould": [("Ġbe", 1.5), ("Ġhave", 1.0), ("Ġnot", 0.9)],
    "Ġmay": [("Ġbe", 1.5), ("Ġhave", 1.0), ("Ġnot", 0.8)],
    "Ġmight": [("Ġbe", 1.5), ("Ġhave", 1.0)],
    "Ġmust": [("Ġbe", 1.5), ("Ġhave", 1.0)],
    "Ġdid": [("Ġnot", 1.6), ("n", 0.7)],
    "Ġdo": [("Ġnot", 1.5), ("Ġyou", 0.8), ("n", 0.7)],
    "Ġdoes": [("Ġnot", 1.6), ("n", 0.7)],
    # Contractions
    "Ġdidn": [("'t", 3.6)],
    "Ġdon": [("'t", 3.6)],
    "Ġdoesn": [("'t", 3.6)],
    "Ġwasn": [("'t", 3.6)],
    "Ġweren": [("'t", 3.6)],
    "Ġisn": [("'t", 3.6)],
    "Ġaren": [("'t", 3.6)],
    "Ġwouldn": [("'t", 3.6)],
    "Ġcouldn": [("'t", 3.6)],
    "Ġshouldn": [("'t", 3.6)],
    "Ġwon": [("'t", 2.2)],
    "Ġhasn": [("'t", 3.6)],
    "Ġhaven": [("'t", 3.6)],
    "Ġhadn": [("'t", 3.6)],
    "Ġain": [("'t", 3.6)],
    "ĠI": [("'m", 1.2), ("'ll", 0.9), ("'d", 0.9), ("'ve", 0.9), ("Ġwas", 1.1), ("Ġam", 1.0), ("Ġhave", 1.0), ("Ġwant", 0.9), ("Ġcan", 0.9), ("Ġdon", 0.9), ("Ġwill", 0.8), ("Ġthink", 0.8), ("Ġknow", 0.8), ("Ġhad", 0.8)],
    "ĠHe": [("Ġwas", 1.6), ("Ġhad", 1.2), ("Ġsaid", 1.1), ("Ġwanted", 1.0), ("Ġcould", 0.9), ("Ġwould", 0.8), ("Ġsaw", 0.8), ("Ġwent", 0.8), ("Ġfelt", 0.8), ("Ġdecided", 0.7), ("Ġlooked", 0.7), ("Ġsmiled", 0.7), ("Ġis", 0.7), ("Ġdid", 0.7), ("'s", 0.6)],
    "Ġhe": [("Ġwas", 1.6), ("Ġhad", 1.2), ("Ġsaid", 1.0), ("Ġcould", 1.0), ("Ġwould", 0.9), ("Ġwanted", 0.9), ("Ġsaw", 0.8), ("Ġwent", 0.7), ("Ġdid", 0.7), ("Ġis", 0.7), ("'s", 0.6)],
    "ĠShe": [("Ġwas", 1.6), ("Ġhad", 1.2), ("Ġsaid", 1.1), ("Ġwanted", 1.0), ("Ġcould", 0.9), ("Ġwould", 0.8), ("Ġsaw", 0.8), ("Ġwent", 0.8), ("Ġfelt", 0.8), ("Ġdecided", 0.7), ("Ġlooked", 0.7), ("Ġsmiled", 0.7), ("Ġis", 0.7), ("Ġdid", 0.7), ("'s", 0.6)],
    "Ġshe": [("Ġwas", 1.6), ("Ġhad", 1.2), ("Ġsaid", 1.0), ("Ġcould", 1.0), ("Ġwould", 0.9), ("Ġwanted", 0.9), ("Ġsaw", 0.8), ("Ġwent", 0.7), ("Ġdid", 0.7), ("Ġis", 0.7), ("'s", 0.6)],
    "ĠThey": [("Ġwere", 1.6), ("Ġhad", 1.1), ("Ġplayed", 0.9), ("Ġwent", 0.9), ("Ġall", 0.8), ("Ġare", 0.8), ("Ġcould", 0.8), ("Ġwould", 0.8), ("Ġdecided", 0.7), ("Ġlaughed", 0.7)],
    "Ġthey": [("Ġwere", 1.6), ("Ġhad", 1.1), ("Ġare", 0.9), ("Ġcould", 0.9), ("Ġwould", 0.9), ("Ġall", 0.7), ("Ġwent", 0.7)],
    "ĠIt": [("Ġwas", 1.9), ("Ġis", 1.5), ("'s", 1.0), ("Ġhad", 0.9), ("Ġwould", 0.8)],
    "Ġit": [("Ġwas", 1.8), ("Ġis", 1.4), ("'s", 0.9), ("Ġhad", 0.8), ("Ġwould", 0.7), (".", 0.7), (",", 0.6)],
    "ĠThere": [("Ġwas", 1.8), ("Ġwere", 1.4), ("Ġis", 1.3), ("Ġare", 1.2)],
    "Ġthere": [("Ġwas", 1.7), ("Ġwere", 1.3), ("Ġis", 1.2), ("Ġare", 1.1), (".", 0.6), (",", 0.5)],
    "ĠOnce": [("Ġupon", 2.8)],
    "Once": [("Ġupon", 3.0)],
    "Ġupon": [("Ġa", 2.6)],
    "ĠOne": [("Ġday", 2.4), ("Ġof", 1.5)],
    "One": [("Ġday", 2.6), ("Ġof", 1.5)],
    "Ġone": [("Ġof", 1.9), ("Ġday", 1.2)],
    "Ġeach": [("Ġother", 1.8)],
    "Ġsuch": [("Ġas", 2.4), ("Ġa", 1.2)],
    "Ġwell": [("Ġas", 1.5), (".", 0.6), (",", 0.6)],
    "Ġable": [("Ġto", 2.8)],
    "Ġwant": [("Ġto", 2.4)],
    "Ġwanted": [("Ġto", 2.6)],
    "Ġdecided": [("Ġto", 2.6)],
    "Ġtried": [("Ġto", 2.5)],
    "Ġstarted": [("Ġto", 2.3)],
    "Ġbegan": [("Ġto", 2.3)],
    "Ġgoing": [("Ġto", 2.5)],
    "Ġused": [("Ġto", 1.8), ("Ġin", 0.9), ("Ġfor", 0.9), ("Ġas", 0.8), ("Ġthe", 0.8)],
    "Ġknown": [("Ġas", 2.1), ("Ġfor", 1.5), ("Ġto", 1.1)],
    "Ġmade": [("Ġof", 1.3), ("Ġa", 1.2), ("Ġthe", 1.0), ("Ġhim", 0.8), ("Ġher", 0.8), ("Ġit", 0.8), ("Ġup", 0.8)],
    "Ġout": [("Ġof", 2.1), ("Ġthe", 1.0), ("Ġto", 0.8), (".", 0.6)],
    "Ġup": [("Ġto", 1.3), ("Ġthe", 1.1), ("Ġin", 0.9), ("Ġand", 0.8), (".", 0.7)],
    "Ġback": [("Ġto", 1.7), ("Ġin", 0.9), ("Ġat", 0.8), ("Ġhome", 0.8), (".", 0.7)],
    "Ġaway": [("Ġfrom", 1.5), (".", 0.9), (",", 0.6)],
    "Ġfront": [("Ġof", 2.5)],
    "Ġtop": [("Ġof", 2.4)],
    "Ġmiddle": [("Ġof", 2.4)],
    "Ġend": [("Ġof", 2.3), (".", 0.8)],
    "Ġpart": [("Ġof", 2.3)],
    "Ġlot": [("Ġof", 2.5)],
    "Ġlots": [("Ġof", 2.5)],
    "Ġkind": [("Ġof", 2.1)],
    "Ġsort": [("Ġof", 2.1)],
    "Ġnumber": [("Ġof", 2.3)],
    "Ġrest": [("Ġof", 2.2)],
    "Ġmost": [("Ġof", 1.5)],
    "Ġsome": [("Ġof", 1.4)],
    "Ġmany": [("Ġof", 1.2)],
    "Ġall": [("Ġof", 1.4), ("Ġthe", 1.4)],
    "Ġboth": [("Ġof", 1.1), ("Ġthe", 1.0)],
    "Ġmore": [("Ġthan", 1.9)],
    "Ġless": [("Ġthan", 1.8)],
    "Ġrather": [("Ġthan", 2.0)],
    "Ġother": [("Ġthan", 1.0), ("Ġhand", 0.8)],
    "Ġbecause": [("Ġof", 1.4), ("Ġhe", 0.9), ("Ġshe", 0.9), ("Ġit", 0.9), ("Ġthey", 0.8), ("Ġthe", 0.8)],
    "Ġinstead": [("Ġof", 2.4)],
    "Ġaccording": [("Ġto", 2.7)],
    "Ġdue": [("Ġto", 2.6)],
    "Ġnext": [("Ġto", 2.0), ("Ġday", 1.3)],
    "Ġclose": [("Ġto", 2.0)],
    "Ġthank": [("Ġyou", 2.5)],
    "ĠThank": [("Ġyou", 2.7)],
    "ĠNew": [("ĠYork", 1.8)],
    "ĠUnited": [("ĠStates", 2.3), ("ĠKingdom", 1.1)],
    "ĠWorld": [("ĠWar", 1.9)],
    "Ġlittle": [("Ġgirl", 1.4), ("Ġboy", 1.4), ("Ġbit", 1.0)],
    "Ġvery": [("Ġhappy", 1.0), ("Ġexcited", 0.9), ("Ġmuch", 0.9), ("Ġbig", 0.8), ("Ġgood", 0.8), ("Ġsad", 0.7)],
    "Ġso": [("Ġhappy", 0.9), ("Ġexcited", 0.9), ("Ġmuch", 0.9), ("Ġthat", 0.8), ("Ġhe", 0.7), ("Ġshe", 0.7)],
    "Ġsaid": [(",", 1.0), ("Ġto", 1.0), ("Ġthe", 0.9), ("Ġthat", 0.9), (".", 0.7)],
    "Ġasked": [(",", 0.9), ("Ġthe", 0.9), ("Ġhim", 0.9), ("Ġher", 0.9), ("Ġif", 0.8), (".", 0.7)],
    "Ġ=": [("Ġ=", 2.2)],
    "=": [("Ġ=", 2.4)],
    ",": [("Ġand", 1.4), ("Ġthe", 1.1), ("Ġbut", 1.0), ("Ġhe", 0.9), ("Ġshe", 0.9), ("Ġit", 0.8), ("Ġa", 0.8), ("Ġwhich", 0.8), ("Ġwho", 0.8), ("Ġin", 0.7), ("Ġ\"", 0.7), ("Ġso", 0.7)],
    ".": [("ĠThe", 1.3), ("ĠHe", 1.2), ("ĠShe", 1.2), ("ĠIt", 1.1), ("ĠThey", 1.0), ("ĠIn", 0.9), ("Ġ\"", 0.8), ("ĠOne", 0.7), ("ĠBut", 0.7), ("ĠThen", 0.7), ("ĠAfter", 0.6), ("Ċ", 0.5)],
}

EXACT_TRIGRAMS: list[tuple[str, str, list[tuple[str, float]]]] = [
    ("Once", "Ġupon", [("Ġa", 3.6)]),
    ("ĠOnce", "Ġupon", [("Ġa", 3.6)]),
    ("Ġupon", "Ġa", [("Ġtime", 3.8)]),
    ("Ġa", "Ġtime", [(",", 2.5), ("Ġthere", 1.3)]),
    ("One", "Ġday", [(",", 2.8)]),
    ("ĠOne", "Ġday", [(",", 2.8)]),
    ("Ġone", "Ġof", [("Ġthe", 2.7)]),
    ("ĠOne", "Ġof", [("Ġthe", 2.7)]),
    ("One", "Ġof", [("Ġthe", 2.7)]),
    ("Ġout", "Ġof", [("Ġthe", 2.4)]),
    ("Ġin", "Ġfront", [("Ġof", 3.4)]),
    ("Ġon", "Ġtop", [("Ġof", 3.2)]),
    ("Ġas", "Ġwell", [("Ġas", 3.2)]),
    ("Ġin", "Ġorder", [("Ġto", 3.2)]),
    ("Ġin", "Ġthe", [("Ġmiddle", 0.9), ("Ġpark", 0.7), ("Ġworld", 0.7), ("ĠUnited", 0.7), ("Ġfirst", 0.7), ("Ġsame", 0.7), ("Ġend", 0.7)]),
    ("Ġthe", "Ġend", [("Ġof", 2.3), (".", 1.2)]),
    ("Ġthe", "Ġmiddle", [("Ġof", 2.9)]),
    ("Ġthe", "Ġrest", [("Ġof", 2.7)]),
    ("Ġa", "Ġlot", [("Ġof", 2.9)]),
    ("Ġat", "Ġthe", [("Ġend", 1.0), ("Ġsame", 1.0), ("Ġtime", 0.9)]),
    ("Ġat", "Ġleast", [("Ġone", 0.9), ("Ġtwo", 0.9)]),
    ("Ġeach", "Ġother", [(".", 1.5), (",", 1.0)]),
    ("ĠThere", "Ġwas", [("Ġa", 2.3), ("Ġno", 0.8)]),
    ("Ġthere", "Ġwas", [("Ġa", 2.3), ("Ġno", 0.8)]),
    ("Ġwas", "Ġa", [("Ġlittle", 1.4), ("Ġvery", 1.0), ("Ġbig", 0.8)]),
    ("Ġa", "Ġlittle", [("Ġgirl", 1.7), ("Ġboy", 1.7), ("Ġbit", 1.2)]),
    ("Ġthe", "Ġnext", [("Ġday", 2.2)]),
    ("ĠThe", "Ġnext", [("Ġday", 2.4)]),
    ("Ġfrom", "Ġthen", [("Ġon", 2.7)]),
    ("Ġever", "Ġafter", [(".", 2.7)]),
    ("Ġhappily", "Ġever", [("Ġafter", 3.6)]),
    ("Ġthe", "ĠUnited", [("ĠStates", 2.9)]),
    ("Ġin", "ĠNew", [("ĠYork", 2.7)]),
    ("Ġwould", "Ġlike", [("Ġto", 2.6)]),
    ("Ġnot", "Ġonly", [("Ġthe", 1.0), ("Ġa", 0.9)]),
    ("Ġso", "Ġmuch", [("Ġthat", 1.2), (".", 1.0)]),
    ("Ġvery", "Ġmuch", [(".", 1.5), (",", 0.8)]),
    ("Ġdidn", "'t", [("Ġknow", 1.1), ("Ġwant", 1.1), ("Ġhave", 1.0), ("Ġlike", 0.9), ("Ġsee", 0.8)]),
    ("Ġdon", "'t", [("Ġknow", 1.2), ("Ġwant", 1.1), ("Ġhave", 1.0), ("Ġworry", 1.0), ("Ġlike", 0.9)]),
    ("Ġcouldn", "'t", [("Ġbelieve", 1.0), ("Ġfind", 1.0), ("Ġsee", 1.0), ("Ġhelp", 0.9), ("Ġstop", 0.8)]),
    ("Ġwouldn", "'t", [("Ġbe", 1.2), ("Ġhave", 1.0), ("Ġlet", 0.9)]),
    ("Ġcan", "'t", [("Ġbelieve", 1.0), ("Ġwait", 1.0), ("Ġsee", 0.9), ("Ġdo", 0.9)]),
    # Dialogue attribution: '," said [NAME]' -> suppress comma!
    (',"', "Ġsaid", [(",", -3.0), (".", -2.0)]),
    ('"', "Ġsaid", [(",", -2.5), (".", -1.5)]),
    ("'", "Ġsaid", [(",", -2.5), (".", -1.5)]),
    ("',", "Ġsaid", [(",", -3.0), (".", -2.0)]),
    ('?"', "Ġasked", [(",", -3.0), (".", -2.0)]),
    ('!"', "Ġshouted", [(",", -3.0), (".", -2.0)]),
]


class TokenizerAnalyzer:
    """Extracts deterministic lexical, morphological, and BPE-survival features from tokenizer.json."""

    def __init__(self, inputs_dir: Path, architecture: dict):
        self.architecture = architecture
        self.vocab_size = architecture["config"]["vocab_size"]
        self.eos_id = architecture["config"]["eos_token_id"]
        tok_data = json.loads((inputs_dir / "tokenizer.json").read_text())
        self.vocab: dict[str, int] = tok_data["model"]["vocab"]
        self.inv_vocab: dict[int, str] = {i: t for t, i in self.vocab.items()}
        self.special_ids = {
            t["id"] for t in tok_data.get("added_tokens", []) if t.get("special")
        }
        self.special_ids.add(self.eos_id)
        self.unused_start = max(self.vocab.values()) + 1

        # Precompute BPE merge survival statistics from merges list!
        self.merge_consumed_mass, self.merge_out_degree = self._analyze_bpe_merges(
            tok_data["model"]["merges"]
        )
        self.features = self._build_features()
        self.identity = self._build_identity()

    def _analyze_bpe_merges(self, merges) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Zipfian consumption mass and out-degree for every token in the BPE tree."""
        consumed = torch.zeros(self.vocab_size, dtype=torch.float32)
        out_deg = torch.zeros(self.vocab_size, dtype=torch.float32)
        # Base Zipfian weight of each merge rank r (1-indexed merge rank ~ token rank - 256)
        for m_idx, entry in enumerate(merges):
            a, b = entry.split(" ") if isinstance(entry, str) else entry
            ia = self.vocab.get(a)
            ib = self.vocab.get(b)
            # Merge creates token at rank ~(256 + m_idx); child frequency proxy:
            child_mass = (48.0 + 256.0 + m_idx) ** (-1.15)
            if ia is not None and ia < self.vocab_size:
                consumed[ia] += child_mass
                out_deg[ia] += 1.0
            if ib is not None and ib < self.vocab_size:
                consumed[ib] += child_mass
                out_deg[ib] += 1.0
        return consumed, out_deg

    def _build_identity(self) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(20261214)
        u = torch.randn((self.vocab_size, U_DIM), generator=g, dtype=torch.float32)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        # BOS/EOS gets zero identity so it serves as a clean zero-value attention sink!
        u[self.eos_id].zero_()
        return u

    def _build_features(self) -> torch.Tensor:
        F = torch.zeros((self.vocab_size, F_DIM), dtype=torch.float32)
        F[self.eos_id, F_IDX["is_bos_eos"]] = 1.0

        for tok, idx in self.vocab.items():
            if idx >= self.vocab_size or idx in self.special_ids:
                continue
            has_space = tok.startswith("Ġ")
            form = tok[1:] if has_space else tok
            low = form.lower()

            if tok in ("Ċ", "ĊĊ", "ĊĊĊ"):
                F[idx, F_IDX["is_newline"]] = 1.0
                continue

            if form in (".", "?", "!", ".”", '."', ".'", ".)", "!\"", "?\""):
                F[idx, F_IDX["is_sent_end"]] = 1.0
            elif form == ",":
                F[idx, F_IDX["is_comma"]] = 1.0
            elif form in (";", ":", "-", "–", "—", ")", "]", "...") or tok in ("Ġ-", "Ġ–", "Ġ—"):
                F[idx, F_IDX["is_punct_other"]] = 1.0
            elif form in ('"', "'", "“", "”", "‘", "’", ',"', '."', '?"', '!"', ",'", ".'") or tok in ('Ġ"', "Ġ'", "Ġ“", "Ġ”"):
                F[idx, F_IDX["is_quote"]] = 1.0
            elif form == "=":
                F[idx, F_IDX["is_equals"]] = 1.0
            elif form in ("(", "["):
                F[idx, F_IDX["is_paren_open"]] = 1.0
            elif tok in ("'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "n't", "âĢĻs", "âĢĻt"):
                F[idx, F_IDX["is_contraction"]] = 1.0

            if re.fullmatch(r"\d+", form):
                F[idx, F_IDX["is_digit_tok"]] = 1.0

            is_alpha = form.isascii() and form.isalpha()
            if not is_alpha:
                continue

            if has_space:
                F[idx, F_IDX["is_space_word"]] = 1.0
                if form.islower():
                    F[idx, F_IDX["is_lower_word"]] = 1.0
                elif form[0].isupper() and (len(form) == 1 or form[1:].islower()):
                    F[idx, F_IDX["is_cap_word"]] = 1.0

                starts_vowel = low[0] in "aeiou"
                if low in VOWEL_EXCEPTIONS_CONS:
                    starts_vowel = False
                elif low in VOWEL_EXCEPTIONS_VOWEL:
                    starts_vowel = True
                if starts_vowel:
                    F[idx, F_IDX["is_vowel_start"]] = 1.0
                else:
                    F[idx, F_IDX["is_cons_start"]] = 1.0
            else:
                F[idx, F_IDX["is_subword_cont"]] = 1.0

            if has_space or (form[0].isupper() and len(form) >= 2):
                if low == "the":
                    F[idx, F_IDX["det_the"]] = 1.0
                if low == "a":
                    F[idx, F_IDX["det_a"]] = 1.0
                if low == "an":
                    F[idx, F_IDX["det_an"]] = 1.0
                if low in DET_SG:
                    F[idx, F_IDX["det_sg"]] = 1.0
                if low in DET_PL:
                    F[idx, F_IDX["det_pl"]] = 1.0
                if low in DET_POSS:
                    F[idx, F_IDX["det_poss"]] = 1.0
                if low == "of":
                    F[idx, F_IDX["prep_of"]] = 1.0
                if low == "to":
                    F[idx, F_IDX["prep_to"]] = 1.0
                if low in PREP_OTHER:
                    F[idx, F_IDX["prep_other"]] = 1.0
                if low in CONJ_COORD:
                    F[idx, F_IDX["conj_coord"]] = 1.0
                if low in CONJ_SUBORD:
                    F[idx, F_IDX["conj_subord"]] = 1.0
                if low in PRON_SUBJ_SG:
                    F[idx, F_IDX["pron_subj_sg"]] = 1.0
                if low in PRON_SUBJ_PL:
                    F[idx, F_IDX["pron_subj_pl"]] = 1.0
                if low in AUX_BE_SG:
                    F[idx, F_IDX["aux_be_sg"]] = 1.0
                if low in AUX_BE_PL:
                    F[idx, F_IDX["aux_be_pl"]] = 1.0
                if low in AUX_HAVE_SG:
                    F[idx, F_IDX["aux_have_sg"]] = 1.0
                if low in AUX_HAVE_PL:
                    F[idx, F_IDX["aux_have_pl"]] = 1.0
                if low in AUX_DO_SG:
                    F[idx, F_IDX["aux_do_sg"]] = 1.0
                if low in AUX_DO_PL:
                    F[idx, F_IDX["aux_do_pl"]] = 1.0
                if low in AUX_MODAL:
                    F[idx, F_IDX["aux_modal"]] = 1.0
                if low in NEGATION_WORDS:
                    F[idx, F_IDX["negation"]] = 1.0
                if low in NPI_WORDS:
                    F[idx, F_IDX["npi_word"]] = 1.0
                if low in WH_WORDS:
                    F[idx, F_IDX["wh_word"]] = 1.0
                if low in INDEF_DET:
                    F[idx, F_IDX["indef_det"]] = 1.0
                if low in DEF_DET:
                    F[idx, F_IDX["def_det"]] = 1.0
                if low == "there":
                    F[idx, F_IDX["there_word"]] = 1.0
                if low in MALE_WORDS:
                    F[idx, F_IDX["male_word"]] = 1.0
                if low in FEMALE_WORDS:
                    F[idx, F_IDX["female_word"]] = 1.0
                if low == "himself":
                    F[idx, F_IDX["refl_male"]] = 1.0
                elif low == "herself":
                    F[idx, F_IDX["refl_female"]] = 1.0
                elif low in ("themselves", "ourselves"):
                    F[idx, F_IDX["refl_pl"]] = 1.0
                elif low in ("itself", "myself", "yourself"):
                    F[idx, F_IDX["refl_sg_other"]] = 1.0
                if low in SPEECH_VERBS:
                    F[idx, F_IDX["speech_verb"]] = 1.0

                # Verb morphology
                if low in VERB_BASE:
                    F[idx, F_IDX["verb_base"]] = 1.0
                if low in VERB_3SG:
                    F[idx, F_IDX["verb_3sg"]] = 1.0
                if low in VERB_PAST_ONLY:
                    F[idx, F_IDX["verb_past_only"]] = 1.0
                if low in VERB_PART_ONLY:
                    F[idx, F_IDX["verb_part_only"]] = 1.0
                if len(low) >= 4 and low.endswith("ed") and low not in ("red", "bed", "fed", "led", "wed", "shed", "sled", "speed", "seed", "need", "feed", "weed", "breed", "bleed", "hundred"):
                    F[idx, F_IDX["verb_ed"]] = 1.0
                if len(low) >= 5 and low.endswith("ing") and low not in ("thing", "king", "ring", "wing", "spring", "string", "bring", "sing", "morning", "evening", "nothing", "something", "anything", "everything", "building", "ceiling", "wedding", "pudding", "meaning", "feeling"):
                    F[idx, F_IDX["verb_ing"]] = 1.0

                # Adjective / Adverb morphology
                if low in ADJ_COMMON or (
                    len(low) >= 5
                    and low.endswith(("ful", "less", "ous", "ive", "able", "ible"))
                ):
                    F[idx, F_IDX["adj_common"]] = 1.0
                if low in ADV_COMMON or (
                    len(low) >= 5
                    and low.endswith("ly")
                    and low not in ("family", "only", "early", "belly", "jelly", "lily", "silly", "billy", "holly", "molly", "sally", "emily", "italy", "july", "reply", "supply", "apply", "fly", "ally", "rally", "valley", "trolley")
                ):
                    F[idx, F_IDX["adv_common"]] = 1.0

                # Clean Noun singular / plural morphology (NO blanket fallback on verbs/function words!)
                if low in IRREG_NOUN_PL:
                    F[idx, F_IDX["noun_pl"]] = 1.0
                elif low in IRREG_NOUN_SG:
                    F[idx, F_IDX["noun_sg"]] = 1.0
                elif has_space and len(low) >= 4 and low not in NON_NOUN_WORDS:
                    if low.endswith(("tion", "ment", "ness", "ity", "ism", "ist", "ship", "hood", "ance", "ence", "er", "or")):
                        F[idx, F_IDX["noun_sg"]] = 1.0
                    elif low.endswith(("tions", "ments", "nesses", "ities", "ships", "ances", "ences", "ers", "ors", "ies")) and not low.endswith("ss"):
                        F[idx, F_IDX["noun_pl"]] = 1.0
                    elif low.endswith("s") and not low.endswith(("ss", "us", "is", "ous", "ics")):
                        F[idx, F_IDX["noun_pl"]] = 0.85
                        F[idx, F_IDX["verb_3sg"]] = 0.35
                    elif not low.endswith(("ed", "ing", "ly")):
                        # Only true content words (excluding verbs/adj/adv/stopwords) get mild noun_sg
                        F[idx, F_IDX["noun_sg"]] = 0.65

                # Stopword vs Content word salience (for attention caches)
                if has_space:
                    if low in STOP_WORDS:
                        F[idx, F_IDX["stop_word"]] = 1.0
                    elif len(low) >= 3:
                        F[idx, F_IDX["content_word"]] = 1.0
                        if idx >= 1800:
                            F[idx, F_IDX["rare_content"]] = 1.0

        return F

    def build_unigram_prior(self, cfg: CircuitConfig) -> torch.Tensor:
        ranks = torch.arange(self.vocab_size, dtype=torch.float32)
        base_mass = (cfg.prior_zipf_offset + ranks).pow(-cfg.prior_zipf_slope)
        # BPE survival inversion: subtract mass consumed by downstream merges!
        if cfg.prior_bpe_survival_weight > 0:
            ratio = (self.merge_consumed_mass / base_mass.clamp_min(1e-12)).clamp(0.0, 0.96)
            surv_factor = (1.0 - cfg.prior_bpe_survival_weight * ratio).clamp_min(0.04)
            prior = base_mass.log() + surv_factor.log()
        else:
            prior = base_mass.log()

        # Byte tokens 0..255: penalize raw control/unused bytes
        prior[:256] -= 2.5

        for tok, idx in self.vocab.items():
            if idx >= self.vocab_size:
                continue
            if idx in self.special_ids:
                prior[idx] -= cfg.prior_special_penalty
                continue
            has_space = tok.startswith("Ġ")
            form = tok[1:] if has_space else tok
            low = form.lower()

            if tok in (",", "."):
                prior[idx] += cfg.prior_comma_period_boost
            elif tok in ("!", "?", ":", ";", "-", '"', "'", "(", ")", "Ġ(", "Ġ-", 'Ġ"'):
                prior[idx] += cfg.prior_punct_boost
            elif tok in ("'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "n't"):
                prior[idx] += 2.3
            elif tok in ("Ċ", "ĊĊ"):
                prior[idx] += 0.4
            elif re.fullmatch(r"\d+", form):
                prior[idx] += cfg.prior_digit_boost
            elif form.isascii() and form.isalpha():
                if has_space:
                    # Penalize 1-2 letter BPE scaffolding fragments (Ġt, Ġth, Ġc, Ġs, Ġp...) that aren't real words!
                    real_short = low in (
                        "a", "i", "an", "as", "at", "be", "by", "do", "go", "he",
                        "if", "in", "is", "it", "me", "my", "no", "of", "oh", "ok",
                        "on", "or", "so", "to", "up", "us", "we",
                    )
                    if len(low) <= 2 and not real_short and self.merge_out_degree[idx] >= 25:
                        prior[idx] -= cfg.prior_bpe_scaffold_penalty
                    else:
                        prior[idx] += cfg.prior_space_word_boost
                        if form.islower():
                            prior[idx] += cfg.prior_lower_boost
                        elif form[0].isupper() and (len(form) == 1 or form[1:].islower()):
                            prior[idx] += cfg.prior_cap_boost
                        if low in STOP_WORDS:
                            prior[idx] += cfg.prior_stopword_boost
                else:
                    if form[0].isupper() and len(form) >= 2 and form[1:].islower():
                        prior[idx] += 0.3
                    else:
                        prior[idx] -= cfg.prior_subword_penalty
            else:
                if not form.isascii():
                    prior[idx] -= cfg.prior_nonascii_penalty
                elif (
                    any(c in tok for c in ("_", "/", "\\", "<", ">", "{", "}", "[", "]", "|", "@", "#", "$", "%", "^", "*", "~", "`"))
                    or tok.startswith("ĠĠ")
                ):
                    prior[idx] -= cfg.prior_code_penalty

        if self.unused_start < self.vocab_size:
            prior[self.unused_start :] -= cfg.prior_special_penalty + 4.0

        prior = prior - prior.mean()
        return prior


def _rope_inv_freq(config: dict) -> torch.Tensor:
    base = config["rope_parameters"]["rope_theta"]
    rotary_dim = int(config["head_dim"] * config["rope_parameters"]["partial_rotary_factor"])
    return 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))


def _set_linear_mlp_block(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    row_offset: int,
    M: torch.Tensor,
    in_slice: slice,
    out_slice: slice,
) -> int:
    """Encode an exact linear map h[out_slice] += M @ h[in_slice] into MLP weights."""
    out_dim, _ = M.shape
    gate_val = 10.0
    silu_val = gate_val / (1.0 + math.exp(-gate_val))
    sl = slice(row_offset, row_offset + out_dim)
    W_gate[sl, D_CONST] = gate_val / C_BALLAST
    W_up[sl, in_slice] = M / silu_val
    idx = torch.arange(out_dim)
    W_down[out_slice.start + idx, row_offset + idx] = 1.0
    return row_offset + out_dim


def _add_and_rule(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    row: int,
    conds: list[tuple[int, float]],  # (residual_dim, weight)
    threshold: float,
    outputs: list[tuple[int, float]],  # (out_residual_dim, delta)
    alpha: float = 10.0,
) -> int:
    """Add a sharp conjunctive SiLU rule: fires when sum(w_i * h[d_i]) > threshold."""
    active = alpha * (1.0 - threshold)
    silu_active = active / (1.0 + math.exp(-active))
    for d, w in conds:
        W_gate[row, d] += alpha * w
    W_gate[row, D_CONST] += -(alpha * threshold) / C_BALLAST
    W_up[row, D_CONST] = (1.0 / silu_active) / C_BALLAST
    for out_d, delta in outputs:
        W_down[out_d, row] += delta
    return row + 1


def compile_active_weights(
    analyzer: TokenizerAnalyzer,
    cfg: CircuitConfig,
    include_embedding: bool = True,
) -> dict[str, torch.Tensor]:
    """Compile ONLY the active tensors (~10 layers + norm + optional embed_tokens) in BF16.

    Fast path for in-memory GPU hillclimbing (~0.15s instead of 4.5s!).
    """
    arch = analyzer.architecture
    config = arch["config"]

    def alloc_layer_tensors(layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}."
        return {
            k: torch.zeros(shape, dtype=torch.float32)
            for k, shape in arch["tensors"].items()
            if k.startswith(prefix)
        }

    tensors: dict[str, torch.Tensor] = {}
    for li in ACTIVE_LAYERS:
        tensors.update(alloc_layer_tensors(li))
    tensors["model.norm.weight"] = torch.zeros(arch["tensors"]["model.norm.weight"], dtype=torch.float32)

    if include_embedding:
        E = torch.zeros(arch["tensors"][arch["embedding"]], dtype=torch.float32)
        prior = analyzer.build_unigram_prior(cfg)
        E[:, D_PRIOR] = E_PRIOR_SCALE * prior
        E[:, D_CONST] = C_BALLAST
        E[:, SL_F_OUT] = E_FEAT_SCALE * analyzer.features
        E[:, SL_U_OUT] = E_ID_SCALE * analyzer.identity
        tensors[arch["embedding"]] = E

    # Final RMSNorm
    norm_w = tensors["model.norm.weight"]
    norm_w[:] = -1.0
    norm_w[D_PRIOR] = (1.0 / E_PRIOR_SCALE) - 1.0
    norm_w[SL_F_OUT] = (1.0 / E_FEAT_SCALE) - 1.0
    norm_w[SL_U_OUT] = (1.0 / E_ID_SCALE) - 1.0

    # Layer 0 MLP: exact routing + self-repeat penalty
    _compile_layer0_routing(tensors, cfg)

    # Layer 1 GatedDeltaNet: sentence-resetting grammatical memory
    if cfg.enable_deltanet_ctx:
        _compile_layer1_deltanet(tensors, cfg)

    # Layer 3 Full Attention: exact RoPE Delta=1 and Delta=2 previous-token shift
    _compile_layer3_prev_tokens(tensors, config)

    # Layer 4 MLP: syntax & class transitions + conjunctive rules
    if cfg.enable_syntax:
        _compile_layer4_syntax(tensors, cfg)

    # Layer 7 Full Attention: 1-gram and 2-gram induction heads
    if cfg.enable_induction:
        _compile_layer7_induction(tensors, config, cfg)

    # Layers 8 & 12 MLPs: exact token-level bigram & trigram KV memories
    if cfg.enable_token_bigrams:
        _compile_layer8_bigrams(tensors, analyzer, cfg)
        _compile_layer12_trigrams(tensors, analyzer, cfg)

    # Layer 11 Full Attention: multi-scale content cache & proper-noun entity cache
    if cfg.enable_cache:
        _compile_layer11_cache(tensors, config, cfg)

    # Layer 15 Full Attention: skip-1 induction & class-matched induction
    if cfg.enable_skip_ind:
        _compile_layer15_skip_and_class_ind(tensors, config, cfg)

    # Layer 19 Full Attention: rare-word specialist cache (LAMBADA & WikiText!)
    if cfg.enable_rare_cache:
        _compile_layer19_rare_cache(tensors, config, cfg)

    return {k: v.to(torch.bfloat16) for k, v in tensors.items()}


def compile_weights(
    analyzer: TokenizerAnalyzer,
    cfg: CircuitConfig,
) -> dict[str, torch.Tensor]:
    """Compile all 321 BF16 tensors for Qwen3.5-0.8B from zero (full checkpoint)."""
    arch = analyzer.architecture
    active = compile_active_weights(analyzer, cfg, include_embedding=True)
    full: dict[str, torch.Tensor] = {}
    for name, shape in arch["tensors"].items():
        if name == "lm_head.weight":
            continue
        if name in active:
            full[name] = active[name]
        else:
            full[name] = torch.zeros(shape, dtype=torch.bfloat16)
    full["lm_head.weight"] = full[arch["embedding"]].clone()
    return full


def _compile_layer0_routing(tensors: dict[str, torch.Tensor], cfg: CircuitConfig):
    g0 = tensors["model.layers.0.mlp.gate_proj.weight"]
    u0 = tensors["model.layers.0.mlp.up_proj.weight"]
    d0 = tensors["model.layers.0.mlp.down_proj.weight"]
    gate_val = 10.0
    silu_val = gate_val / (1.0 + math.exp(-gate_val))
    row = 0

    g0[row, D_CONST] = gate_val / C_BALLAST
    u0[row, D_CONST] = (1.0 / C_BALLAST) / silu_val
    u0[row, D_PRIOR] = -1.0 / silu_val
    d0[D_PRIOR, row] = 1.0
    row += 1

    idx_f = torch.arange(F_DIM)
    g0[row : row + F_DIM, D_CONST] = gate_val / C_BALLAST
    u0[row + idx_f, SL_F_OUT.start + idx_f] = 1.0 / silu_val
    d0[SL_F_OUT.start + idx_f, row + idx_f] = -1.0
    d0[SL_F_CUR.start + idx_f, row + idx_f] = 1.0 / E_FEAT_SCALE
    row += F_DIM

    idx_u = torch.arange(U_DIM)
    g0[row : row + U_DIM, D_CONST] = gate_val / C_BALLAST
    u0[row + idx_u, SL_U_OUT.start + idx_u] = 1.0 / silu_val
    d0[SL_U_OUT.start + idx_u, row + idx_u] = -(1.0 + cfg.self_repeat_penalty / E_ID_SCALE)
    d0[SL_U_CUR.start + idx_u, row + idx_u] = 1.0 / E_ID_SCALE


def _compile_layer1_deltanet(tensors: dict[str, torch.Tensor], cfg: CircuitConfig):
    """Sentence-resetting grammatical state tracker in Layer 1 GatedDeltaNet."""
    p = "model.layers.1.linear_attn"
    in_qkv = tensors[f"{p}.in_proj_qkv.weight"]
    in_z = tensors[f"{p}.in_proj_z.weight"]
    in_b = tensors[f"{p}.in_proj_b.weight"]
    in_a = tensors[f"{p}.in_proj_a.weight"]
    conv = tensors[f"{p}.conv1d.weight"]
    A_log = tensors[f"{p}.A_log"]
    dt_bias = tensors[f"{p}.dt_bias"]
    norm_w = tensors[f"{p}.norm.weight"]
    out_proj = tensors[f"{p}.out_proj.weight"]

    conv[:, 0, 3] = 1.0
    norm_w[:] = 1.0 / (128.0 ** 0.5)
    z_val = 4.0
    z_silu = z_val / (1.0 + math.exp(-z_val))
    q_off, k_off, v_off = 0, 2048, 4096
    out_scale = 1.4 / z_silu

    def setup_latch_head(
        head: int,
        write_feats: list[tuple[int, float]],
        val_writes: list[tuple[int, int, float]],
        reset_on_sent_end: bool = True,
        base_decay_a: float = -6.0,
        reset_a: float = 10.0,
        idle_b: float = -8.0,
    ):
        in_qkv[q_off + head * 128 + 0, D_CONST] = 6.0 / C_BALLAST
        in_qkv[k_off + head * 128 + 0, D_CONST] = 6.0 / C_BALLAST
        in_qkv[v_off + head * 128 + 127, D_CONST] = 4.0 / C_BALLAST
        for v_slot, f_idx, wt in val_writes:
            in_qkv[v_off + head * 128 + v_slot, SL_F_CUR.start + f_idx] = 4.0 * wt
        in_z[head * 128 : (head + 1) * 128, D_CONST] = z_val / C_BALLAST
        A_log[head] = 0.0
        dt_bias[head] = base_decay_a
        if reset_on_sent_end:
            for rf in (F_IDX["is_sent_end"], F_IDX["is_newline"], F_IDX["is_bos_eos"]):
                in_a[head, SL_F_CUR.start + rf] = reset_a
        in_b[head, D_CONST] = idle_b / C_BALLAST
        for wf, bw in write_feats:
            in_b[head, SL_F_CUR.start + wf] = bw

    # Head 0: Gender Latch (high-confidence male/female words only)
    setup_latch_head(
        head=0,
        write_feats=[(F_IDX["male_word"], 14.0), (F_IDX["female_word"], 14.0)],
        val_writes=[(0, F_IDX["male_word"], 1.0), (1, F_IDX["female_word"], 1.0)],
    )
    out_proj[SL_S_CTX.start + 0, 0 * 128 + 0] = out_scale
    out_proj[SL_S_CTX.start + 1, 0 * 128 + 1] = out_scale

    # Head 1: High-Confidence Subject Number Latch (ONLY unambiguous pronouns, det_sg/pl, and strong nouns!)
    # Avoids overwriting plural subjects with ambiguous 0.65 fallback words!
    setup_latch_head(
        head=1,
        write_feats=[
            (F_IDX["pron_subj_sg"], 14.0),
            (F_IDX["pron_subj_pl"], 14.0),
            (F_IDX["det_sg"], 12.0),
            (F_IDX["det_pl"], 12.0),
            (F_IDX["noun_pl"], 11.0),
            (F_IDX["noun_sg"], 9.0),  # only triggers strongly when noun_sg == 1.0 (not 0.65!)
        ],
        val_writes=[
            (0, F_IDX["pron_subj_sg"], 1.2),
            (0, F_IDX["det_sg"], 1.0),
            (0, F_IDX["noun_sg"], 1.0),
            (1, F_IDX["pron_subj_pl"], 1.2),
            (1, F_IDX["det_pl"], 1.0),
            (1, F_IDX["noun_pl"], 1.1),
        ],
        idle_b=-8.5,
    )
    out_proj[SL_S_CTX.start + 2, 1 * 128 + 0] = out_scale
    out_proj[SL_S_CTX.start + 3, 1 * 128 + 1] = out_scale

    # Head 2: Negation / NPI Licensor Latch
    setup_latch_head(
        head=2,
        write_feats=[(F_IDX["negation"], 14.0), (F_IDX["wh_word"], 14.0)],
        val_writes=[(0, F_IDX["negation"], 1.0), (1, F_IDX["wh_word"], 1.0)],
    )
    out_proj[SL_S_CTX.start + 4, 2 * 128 + 0] = out_scale
    out_proj[SL_S_CTX.start + 5, 2 * 128 + 1] = out_scale

    # Head 3: Auxiliary Have / Be Latch (for participles across adverbs)
    setup_latch_head(
        head=3,
        write_feats=[
            (F_IDX["aux_have_sg"], 14.0), (F_IDX["aux_have_pl"], 14.0),
            (F_IDX["aux_be_sg"], 14.0), (F_IDX["aux_be_pl"], 14.0),
        ],
        val_writes=[
            (0, F_IDX["aux_have_sg"], 1.0), (0, F_IDX["aux_have_pl"], 1.0),
            (1, F_IDX["aux_be_sg"], 1.0), (1, F_IDX["aux_be_pl"], 1.0),
        ],
        base_decay_a=-2.2,
    )
    out_proj[SL_S_CTX.start + 6, 3 * 128 + 0] = out_scale
    out_proj[SL_S_CTX.start + 7, 3 * 128 + 1] = out_scale

    # Head 4: Existential "there" Latch
    setup_latch_head(
        head=4,
        write_feats=[(F_IDX["there_word"], 14.0)],
        val_writes=[(0, F_IDX["there_word"], 1.0)],
        base_decay_a=-1.5,
    )
    out_proj[SL_S_CTX.start + 8, 4 * 128 + 0] = out_scale

    # Head 5: Document Register Tracker (expository vs narrative, no sentence reset)
    setup_latch_head(
        head=5,
        write_feats=[
            (F_IDX["is_equals"], 8.0), (F_IDX["is_digit_tok"], 7.0),
            (F_IDX["is_paren_open"], 7.0), (F_IDX["speech_verb"], 8.0),
            (F_IDX["is_quote"], 7.0),
        ],
        val_writes=[
            (0, F_IDX["is_equals"], 1.2), (0, F_IDX["is_digit_tok"], 0.8),
            (0, F_IDX["is_paren_open"], 0.8), (1, F_IDX["speech_verb"], 1.2),
            (1, F_IDX["is_quote"], 0.8),
        ],
        reset_on_sent_end=False,
        base_decay_a=-7.0,
        idle_b=-6.0,
    )
    out_proj[SL_S_CTX.start + 9, 5 * 128 + 0] = out_scale
    out_proj[SL_S_CTX.start + 10, 5 * 128 + 1] = out_scale


def _compile_layer3_prev_tokens(tensors: dict[str, torch.Tensor], config: dict):
    """Exact RoPE-based Delta=1 and Delta=2 previous-token copy heads in Layer 3."""
    p = "model.layers.3.self_attn"
    W_q = tensors[f"{p}.q_proj.weight"]
    W_k = tensors[f"{p}.k_proj.weight"]
    W_v = tensors[f"{p}.v_proj.weight"]
    W_o = tensors[f"{p}.o_proj.weight"]
    q_norm = tensors[f"{p}.q_norm.weight"]
    k_norm = tensors[f"{p}.k_norm.weight"]

    inv_freq = _rope_inv_freq(config)
    q_norm[:] = -1.0
    k_norm[:] = -1.0
    q_norm[:64] = 3.5 - 1.0
    k_norm[:64] = 3.5 - 1.0

    for m in range(32):
        W_k[m, D_CONST] = 1.0 / C_BALLAST
    idx_u = torch.arange(U_DIM)
    idx_f = torch.arange(F_DIM)
    W_v[idx_u, SL_U_CUR.start + idx_u] = 1.0
    W_v[U_DIM + idx_f, SL_F_CUR.start + idx_f] = 1.0

    gate_c = 10.0 / C_BALLAST

    # Q head 0: Delta = 1 -> U_PREV1, F_PREV1
    for m in range(32):
        ang = float(inv_freq[m]) * 1.0
        W_q[m, D_CONST] = math.cos(ang) / C_BALLAST
        W_q[32 + m, D_CONST] = -math.sin(ang) / C_BALLAST
    W_q[256:512, D_CONST] = gate_c
    W_o[SL_U_PREV1.start + idx_u, 0 * 256 + idx_u] = 1.0
    W_o[SL_F_PREV1.start + idx_f, 0 * 256 + U_DIM + idx_f] = 1.0

    # Q head 1: Delta = 2 -> U_PREV2, F_PREV2[:32]
    h1_q, h1_g = 512, 768
    for m in range(32):
        ang = float(inv_freq[m]) * 2.0
        W_q[h1_q + m, D_CONST] = math.cos(ang) / C_BALLAST
        W_q[h1_q + 32 + m, D_CONST] = -math.sin(ang) / C_BALLAST
    W_q[h1_g : h1_g + 256, D_CONST] = gate_c
    idx_f2 = torch.arange(F2_DIM)
    W_o[SL_U_PREV2.start + idx_u, 1 * 256 + idx_u] = 1.0
    W_o[SL_F_PREV2.start + idx_f2, 1 * 256 + U_DIM + idx_f2] = 1.0


def _compile_layer4_syntax(tensors: dict[str, torch.Tensor], cfg: CircuitConfig):
    """Compile English syntactic/grammatical transitions & conjunctive rules into Layer 4 MLP."""
    W_gate = tensors["model.layers.4.mlp.gate_proj.weight"]
    W_up = tensors["model.layers.4.mlp.up_proj.weight"]
    W_down = tensors["model.layers.4.mlp.down_proj.weight"]

    s = cfg.syntax_scale
    M1 = torch.zeros((F_DIM, F_DIM), dtype=torch.float32)
    M2 = torch.zeros((F_DIM, F_DIM), dtype=torch.float32)
    MS = torch.zeros((F_DIM, S_DIM), dtype=torch.float32)

    def r1(src: str, dst: str, w: float):
        M1[F_IDX[dst], F_IDX[src]] += w * s

    def r2(src: str, dst: str, w: float):
        M2[F_IDX[dst], F_IDX[src]] += w * s

    def rs(ctx_i: int, dst: str, w: float):
        MS[F_IDX[dst], ctx_i] += w * s

    # --- 1. Sentence boundaries & capitalization ---
    for src in ("is_sent_end", "is_bos_eos", "is_newline"):
        r1(src, "is_cap_word", cfg.syntax_cap_after_end)
        r1(src, "is_lower_word", -0.9 * cfg.syntax_cap_after_end)
        r1(src, "is_subword_cont", -2.8)
        r1(src, "is_comma", -3.2)
        r1(src, "is_sent_end", -2.8)
        r1(src, "is_contraction", -3.8)

    r1("is_lower_word", "is_cap_word", -0.5)
    r1("is_lower_word", "is_subword_cont", -cfg.syntax_subword_suppress)
    r1("is_comma", "is_lower_word", 0.9)
    r1("is_comma", "is_comma", -3.5)
    r1("is_comma", "is_sent_end", -3.0)
    r1("is_comma", "is_subword_cont", -3.0)
    r1("is_comma", "is_contraction", -3.5)
    r1("is_comma", "conj_coord", 0.9)

    for src in ("is_punct_other", "is_paren_open", "is_equals"):
        r1(src, "is_subword_cont", -2.5)
        r1(src, "is_contraction", -3.0)

    # --- 2. Exact a / an phonological agreement ---
    r1("det_a", "is_cons_start", cfg.syntax_a_an_strength)
    r1("det_a", "is_vowel_start", -cfg.syntax_a_an_strength)
    r1("det_an", "is_vowel_start", cfg.syntax_a_an_strength)
    r1("det_an", "is_cons_start", -cfg.syntax_a_an_strength)

    # --- 3. Determiner -> Content/Noun/Adjective + STRONG stopword/prep/punct suppression! ---
    ds = cfg.syntax_det_stop_suppress
    for det in ("det_the", "det_a", "det_an", "det_sg", "det_pl", "det_poss"):
        r1(det, "adj_common", 1.2)
        r1(det, "content_word", 1.1)
        r1(det, "det_the", -3.0)
        r1(det, "det_a", -3.0)
        r1(det, "det_an", -3.0)
        r1(det, "prep_of", -ds)
        r1(det, "prep_to", -ds)
        r1(det, "prep_other", -ds)
        r1(det, "conj_coord", -ds)
        r1(det, "conj_subord", -ds)
        r1(det, "pron_subj_sg", -ds)
        r1(det, "pron_subj_pl", -ds)
        r1(det, "stop_word", -0.8 * ds)
        r1(det, "is_sent_end", -2.8)
        r1(det, "is_comma", -2.6)
        r1(det, "aux_be_sg", -2.2)
        r1(det, "aux_be_pl", -2.2)
        r1(det, "aux_have_sg", -2.2)
        r1(det, "aux_have_pl", -2.2)
        r1(det, "aux_modal", -2.2)
        r1(det, "is_subword_cont", -2.5)
        r1(det, "is_contraction", -3.0)

    # Note: "that" can be subordinator (followed by pronoun/det), so soften det_sg stopword suppression slightly
    r1("det_sg", "pron_subj_sg", 0.6 * ds)
    r1("det_sg", "pron_subj_pl", 0.6 * ds)
    r1("det_sg", "det_the", 0.5 * ds)

    # Singular vs Plural Determiner-Noun Agreement (local + skip-1 across adjectives!)
    for det in ("det_a", "det_an", "det_sg"):
        r1(det, "noun_sg", cfg.syntax_det_noun_strength)
        r1(det, "noun_pl", -cfg.syntax_det_noun_strength)
        r2(det, "noun_sg", 0.65 * cfg.syntax_det_noun_strength)
        r2(det, "noun_pl", -0.65 * cfg.syntax_det_noun_strength)
    r1("det_pl", "noun_pl", cfg.syntax_det_noun_strength)
    r1("det_pl", "noun_sg", -cfg.syntax_det_noun_strength)
    r2("det_pl", "noun_pl", 0.65 * cfg.syntax_det_noun_strength)
    r2("det_pl", "noun_sg", -0.65 * cfg.syntax_det_noun_strength)

    # --- 4. Subject-Verb Agreement ---
    sv = cfg.syntax_subj_verb_strength
    r1("pron_subj_sg", "aux_be_sg", sv)
    r1("pron_subj_sg", "aux_have_sg", sv)
    r1("pron_subj_sg", "aux_do_sg", sv)
    r1("pron_subj_sg", "verb_3sg", sv)
    r1("pron_subj_sg", "aux_be_pl", -sv)
    r1("pron_subj_sg", "aux_have_pl", -0.4 * sv)
    r1("pron_subj_sg", "aux_do_pl", -0.4 * sv)
    r1("pron_subj_sg", "verb_base", -0.8 * sv)

    r1("pron_subj_pl", "aux_be_pl", sv)
    r1("pron_subj_pl", "aux_have_pl", sv)
    r1("pron_subj_pl", "aux_do_pl", sv)
    r1("pron_subj_pl", "verb_base", sv)
    r1("pron_subj_pl", "aux_be_sg", -sv)
    r1("pron_subj_pl", "aux_have_sg", -sv)
    r1("pron_subj_pl", "aux_do_sg", -sv)
    r1("pron_subj_pl", "verb_3sg", -sv)

    r1("noun_sg", "aux_be_sg", 0.85 * sv)
    r1("noun_sg", "aux_have_sg", 0.85 * sv)
    r1("noun_sg", "aux_do_sg", 0.85 * sv)
    r1("noun_sg", "verb_3sg", 0.75 * sv)
    r1("noun_sg", "aux_be_pl", -0.85 * sv)
    r1("noun_sg", "verb_base", -0.5 * sv)

    r1("noun_pl", "aux_be_pl", 0.85 * sv)
    r1("noun_pl", "aux_have_pl", 0.85 * sv)
    r1("noun_pl", "aux_do_pl", 0.85 * sv)
    r1("noun_pl", "verb_base", 0.75 * sv)
    r1("noun_pl", "aux_be_sg", -0.85 * sv)
    r1("noun_pl", "aux_have_sg", -0.85 * sv)
    r1("noun_pl", "aux_do_sg", -0.85 * sv)
    r1("noun_pl", "verb_3sg", -0.75 * sv)

    # --- 5. Irregular Past Participle vs Simple Past ---
    pp = cfg.syntax_participle_strength
    for aux in ("aux_have_sg", "aux_have_pl", "aux_be_sg", "aux_be_pl"):
        r1(aux, "verb_part_only", pp)
        r1(aux, "verb_ed", 0.7 * pp)
        r1(aux, "verb_past_only", -pp)
        r1(aux, "verb_3sg", -0.8 * pp)
        r2(aux, "verb_part_only", 0.55 * pp)
        r2(aux, "verb_past_only", -0.55 * pp)
    for aux in ("aux_be_sg", "aux_be_pl"):
        r1(aux, "verb_ing", 0.6 * pp)
        r1(aux, "adj_common", 0.7)
    for det in ("det_the", "det_a", "det_an", "det_sg", "det_pl", "det_poss"):
        r1(det, "verb_part_only", 0.75 * pp)
        r1(det, "verb_past_only", -0.9 * pp)
    for subj in ("pron_subj_sg", "pron_subj_pl", "noun_sg", "noun_pl"):
        r1(subj, "verb_past_only", 0.65 * pp)
        r1(subj, "verb_part_only", -0.85 * pp)

    # --- 6. Infinitives after "to", modals, and do-support ---
    for src in ("prep_to", "aux_modal", "aux_do_sg", "aux_do_pl"):
        r1(src, "verb_base", 1.9)
        r1(src, "verb_3sg", -1.7)
        r1(src, "verb_past_only", -1.9)
        r1(src, "verb_part_only", -1.6)
        r1(src, "verb_ed", -1.5)
        r1(src, "verb_ing", -1.3)
    r1("prep_to", "det_the", 1.1)
    r1("prep_to", "det_a", 0.8)

    # --- 7. Prepositions -> determiners / nouns / content words ---
    for prep in ("prep_of", "prep_other"):
        r1(prep, "det_the", 1.2)
        r1(prep, "det_a", 0.7)
        r1(prep, "det_poss", 0.8)
        r1(prep, "content_word", 0.8)
        r1(prep, "noun_sg", 0.6)
        r1(prep, "noun_pl", 0.6)
        r1(prep, "is_sent_end", -1.8)
        r1(prep, "is_comma", -1.5)
        r1(prep, "is_subword_cont", -2.2)

    # --- 8. Adjective -> Noun / Content Word ---
    r1("adj_common", "noun_sg", 1.0)
    r1("adj_common", "noun_pl", 0.9)
    r1("adj_common", "content_word", 0.8)
    r1("adj_common", "is_subword_cont", -2.0)

    # --- 9. Sentence-state rules from Layer 1 GatedDeltaNet ---
    if cfg.enable_deltanet_ctx:
        rs(0, "refl_male", cfg.ctx_anaphor_strength)
        rs(0, "refl_female", -cfg.ctx_anaphor_strength)
        rs(1, "refl_female", cfg.ctx_anaphor_strength)
        rs(1, "refl_male", -cfg.ctx_anaphor_strength)

        rs(2, "refl_pl", -0.8 * cfg.ctx_anaphor_strength)
        rs(2, "refl_male", 0.4 * cfg.ctx_anaphor_strength)
        rs(2, "refl_female", 0.4 * cfg.ctx_anaphor_strength)
        rs(2, "refl_sg_other", 0.6 * cfg.ctx_anaphor_strength)
        rs(3, "refl_pl", cfg.ctx_anaphor_strength)
        rs(3, "refl_male", -0.7 * cfg.ctx_anaphor_strength)
        rs(3, "refl_female", -0.7 * cfg.ctx_anaphor_strength)
        rs(3, "refl_sg_other", -0.7 * cfg.ctx_anaphor_strength)

        rs(2, "aux_be_sg", cfg.ctx_subj_verb_strength)
        rs(2, "aux_have_sg", cfg.ctx_subj_verb_strength)
        rs(2, "aux_do_sg", cfg.ctx_subj_verb_strength)
        rs(2, "verb_3sg", 0.7 * cfg.ctx_subj_verb_strength)
        rs(2, "aux_be_pl", -cfg.ctx_subj_verb_strength)
        rs(3, "aux_be_pl", cfg.ctx_subj_verb_strength)
        rs(3, "aux_have_pl", cfg.ctx_subj_verb_strength)
        rs(3, "aux_do_pl", cfg.ctx_subj_verb_strength)
        rs(3, "verb_base", 0.5 * cfg.ctx_subj_verb_strength)
        rs(3, "aux_be_sg", -cfg.ctx_subj_verb_strength)
        rs(3, "aux_have_sg", -cfg.ctx_subj_verb_strength)
        rs(3, "aux_do_sg", -cfg.ctx_subj_verb_strength)

        rs(4, "npi_word", cfg.ctx_npi_strength)
        rs(5, "npi_word", 0.7 * cfg.ctx_npi_strength)

        rs(6, "verb_part_only", cfg.ctx_participle_strength)
        rs(6, "verb_past_only", -cfg.ctx_participle_strength)
        rs(7, "verb_part_only", 0.7 * cfg.ctx_participle_strength)
        rs(7, "verb_past_only", -0.7 * cfg.ctx_participle_strength)

        rs(8, "indef_det", cfg.syntax_existential_strength)
        rs(8, "def_det", -cfg.syntax_existential_strength)

        rs(9, "is_equals", cfg.ctx_style_strength * 1.5)
        rs(9, "is_digit_tok", cfg.ctx_style_strength * 1.2)
        rs(9, "is_paren_open", cfg.ctx_style_strength)
        rs(9, "prep_of", cfg.ctx_style_strength * 0.8)
        rs(10, "speech_verb", cfg.ctx_style_strength * 1.4)
        rs(10, "is_quote", cfg.ctx_style_strength * 1.2)
        rs(10, "pron_subj_sg", cfg.ctx_style_strength * 0.8)
        rs(10, "adj_common", cfg.ctx_style_strength * 0.6)

    row = 0
    row = _set_linear_mlp_block(W_gate, W_up, W_down, row, M1, SL_F_CUR, SL_F_OUT)
    row = _set_linear_mlp_block(W_gate, W_up, W_down, row, M2, SL_F_PREV1, SL_F_OUT)
    if cfg.enable_deltanet_ctx:
        row = _set_linear_mlp_block(W_gate, W_up, W_down, row, MS, SL_S_CTX, SL_F_OUT)
        gate_val = 10.0
        silu_val = gate_val / (1.0 + math.exp(-gate_val))
        W_gate[row, D_CONST] = gate_val / C_BALLAST
        W_up[row, D_CONST] = (-0.5 * cfg.ctx_npi_strength * s / C_BALLAST) / silu_val
        W_down[SL_F_OUT.start + F_IDX["npi_word"], row] = 1.0
        row += 1

    # --- 10. Nonlinear Conjunctive Syntax Rules ---
    # Rule A: '..." said' -> speaker name or pronoun (boost is_cap_word & pron_subj, crush comma!)
    row = _add_and_rule(
        W_gate, W_up, W_down, row,
        conds=[(SL_F_PREV1.start + F_IDX["is_quote"], 0.5), (SL_F_CUR.start + F_IDX["speech_verb"], 0.5)],
        threshold=0.75,
        outputs=[
            (SL_F_OUT.start + F_IDX["is_cap_word"], 2.4 * s),
            (SL_F_OUT.start + F_IDX["is_comma"], -3.5 * s),
            (SL_F_OUT.start + F_IDX["is_sent_end"], -2.5 * s),
        ],
    )
    # Rule B: '(det_sg at t-1) AND (adj at t)' -> strong noun_sg, suppress noun_pl
    row = _add_and_rule(
        W_gate, W_up, W_down, row,
        conds=[(SL_F_PREV1.start + F_IDX["det_sg"], 0.5), (SL_F_CUR.start + F_IDX["adj_common"], 0.5)],
        threshold=0.75,
        outputs=[
            (SL_F_OUT.start + F_IDX["noun_sg"], 1.8 * s),
            (SL_F_OUT.start + F_IDX["noun_pl"], -1.8 * s),
        ],
    )
    # Rule C: '(det_pl at t-1) AND (adj at t)' -> strong noun_pl, suppress noun_sg
    row = _add_and_rule(
        W_gate, W_up, W_down, row,
        conds=[(SL_F_PREV1.start + F_IDX["det_pl"], 0.5), (SL_F_CUR.start + F_IDX["adj_common"], 0.5)],
        threshold=0.75,
        outputs=[
            (SL_F_OUT.start + F_IDX["noun_pl"], 1.8 * s),
            (SL_F_OUT.start + F_IDX["noun_sg"], -1.8 * s),
        ],
    )


def _compile_layer7_induction(
    tensors: dict[str, torch.Tensor], config: dict, cfg: CircuitConfig
):
    """Exact 1-gram and 2-gram Induction Heads in Layer 7 Full Attention."""
    p = "model.layers.7.self_attn"
    W_q = tensors[f"{p}.q_proj.weight"]
    W_k = tensors[f"{p}.k_proj.weight"]
    W_v = tensors[f"{p}.v_proj.weight"]
    W_o = tensors[f"{p}.o_proj.weight"]
    q_norm = tensors[f"{p}.q_norm.weight"]
    k_norm = tensors[f"{p}.k_norm.weight"]

    pass_scale = (cfg.ind1_temp / 16.0) ** 0.5
    q_norm[:] = -1.0
    k_norm[:] = -1.0
    q_norm[64:] = pass_scale - 1.0
    k_norm[64:] = pass_scale - 1.0
    q_norm[20:32] = 0.25 - 1.0
    k_norm[20:32] = 0.25 - 1.0

    gate_c = 10.0 / C_BALLAST
    idx_u = torch.arange(U_DIM)

    # KV Head 0 & Q Head 0: 1-gram induction ([A][B] ... [A] -> [B])
    n1 = 191
    idx1 = torch.arange(n1)
    W_k[20:32, D_CONST] = 0.2 / C_BALLAST
    W_q[20:32, D_CONST] = 0.2 / C_BALLAST
    W_k[64 + idx1, SL_U_PREV1.start + idx1] = 1.0
    W_k[255, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_q[64 + idx1, SL_U_CUR.start + idx1] = 1.0
    W_q[255, D_CONST] = cfg.ind1_sink / C_BALLAST
    W_v[idx_u, SL_U_CUR.start + idx_u] = 1.0
    # Gate 1-gram induction gently on stopwords (2-gram induction handles multi-token stopword phrases!)
    W_q[256:512, D_CONST] = 2.4 / C_BALLAST
    W_q[256:512, SL_F_CUR.start + F_IDX["stop_word"]] = -cfg.ind1_stop_damp
    W_q[256:512, SL_F_CUR.start + F_IDX["is_comma"]] = -cfg.ind1_stop_damp
    W_q[256:512, SL_F_CUR.start + F_IDX["is_sent_end"]] = -cfg.ind1_stop_damp
    W_o[SL_U_OUT.start + idx_u, 0 * 256 + idx_u] = cfg.ind1_gain

    # KV Head 1 & Q Head 4: 2-gram induction ([A][B][C] ... [A][B] -> [C])
    k1, v1 = 256, 256
    q4, g4 = 4 * 512, 4 * 512 + 256
    n2 = 95
    idx2 = torch.arange(n2)
    W_k[k1 + 20 : k1 + 32, D_CONST] = 0.2 / C_BALLAST
    W_q[q4 + 20 : q4 + 32, D_CONST] = 0.2 / C_BALLAST
    W_k[k1 + 64 + idx2, SL_U_PREV1.start + idx2] = 1.0
    W_k[k1 + 64 + n2 + idx2, SL_U_PREV2.start + idx2] = 1.0
    W_k[k1 + 255, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_q[q4 + 64 + idx2, SL_U_CUR.start + idx2] = 1.0
    W_q[q4 + 64 + n2 + idx2, SL_U_PREV1.start + idx2] = 1.0
    W_q[q4 + 255, D_CONST] = cfg.ind2_sink / C_BALLAST
    W_v[v1 + idx_u, SL_U_CUR.start + idx_u] = 1.0
    W_q[g4 : g4 + 256, D_CONST] = gate_c
    W_o[SL_U_OUT.start + idx_u, 4 * 256 + idx_u] = cfg.ind2_gain


def _compile_layer8_bigrams(
    tensors: dict[str, torch.Tensor], analyzer: TokenizerAnalyzer, cfg: CircuitConfig
):
    W_gate = tensors["model.layers.8.mlp.gate_proj.weight"]
    W_up = tensors["model.layers.8.mlp.up_proj.weight"]
    W_down = tensors["model.layers.8.mlp.down_proj.weight"]

    vocab = analyzer.vocab
    U = analyzer.identity
    alpha = cfg.kv_gate_alpha
    tau = cfg.kv_gate_tau
    active_gate = alpha * (1.0 - tau)
    silu_active = active_gate / (1.0 + math.exp(-active_gate))

    row = 0
    for src_tok, targets in EXACT_BIGRAMS.items():
        src_id = vocab.get(src_tok)
        if src_id is None:
            continue
        target_vec = torch.zeros(U_DIM, dtype=torch.float32)
        any_valid = False
        for dst_tok, wt in targets:
            dst_id = vocab.get(dst_tok)
            if dst_id is not None:
                target_vec += wt * U[dst_id]
                any_valid = True
        if not any_valid:
            continue
        W_gate[row, SL_U_CUR] = alpha * U[src_id]
        W_gate[row, D_CONST] = -(alpha * tau) / C_BALLAST
        W_up[row, D_CONST] = (cfg.bigram_gain / silu_active) / C_BALLAST
        W_down[SL_U_OUT, row] = target_vec
        row += 1
        if row >= W_gate.shape[0]:
            break


def _compile_layer12_trigrams(
    tensors: dict[str, torch.Tensor], analyzer: TokenizerAnalyzer, cfg: CircuitConfig
):
    W_gate = tensors["model.layers.12.mlp.gate_proj.weight"]
    W_up = tensors["model.layers.12.mlp.up_proj.weight"]
    W_down = tensors["model.layers.12.mlp.down_proj.weight"]

    vocab = analyzer.vocab
    U = analyzer.identity
    alpha = cfg.kv_gate_alpha * 1.2
    tau = 0.72
    active_gate = alpha * (1.0 - tau)
    silu_active = active_gate / (1.0 + math.exp(-active_gate))

    row = 0
    for tok_prev, tok_cur, targets in EXACT_TRIGRAMS:
        id_prev = vocab.get(tok_prev)
        id_cur = vocab.get(tok_cur)
        if id_prev is None or id_cur is None:
            continue
        target_vec = torch.zeros(U_DIM, dtype=torch.float32)
        any_valid = False
        for dst_tok, wt in targets:
            dst_id = vocab.get(dst_tok)
            if dst_id is not None:
                target_vec += wt * U[dst_id]
                any_valid = True
        if not any_valid:
            continue
        W_gate[row, SL_U_PREV1] = 0.5 * alpha * U[id_prev]
        W_gate[row, SL_U_CUR] = 0.5 * alpha * U[id_cur]
        W_gate[row, D_CONST] = -(alpha * tau) / C_BALLAST
        W_up[row, D_CONST] = (cfg.trigram_gain / silu_active) / C_BALLAST
        W_down[SL_U_OUT, row] = target_vec
        row += 1
        if row >= W_gate.shape[0]:
            break


def _compile_layer11_cache(
    tensors: dict[str, torch.Tensor], config: dict, cfg: CircuitConfig
):
    """Multi-scale Content-Word Cache (KV0, 2 Q heads) & Proper-Noun Entity Cache (KV1, 2 Q heads)."""
    p = "model.layers.11.self_attn"
    W_q = tensors[f"{p}.q_proj.weight"]
    W_k = tensors[f"{p}.k_proj.weight"]
    W_v = tensors[f"{p}.v_proj.weight"]
    W_o = tensors[f"{p}.o_proj.weight"]
    q_norm = tensors[f"{p}.q_norm.weight"]
    k_norm = tensors[f"{p}.k_norm.weight"]

    s_pass = (cfg.cache_temp / 16.0) ** 0.5
    q_norm[:] = -1.0
    k_norm[:] = -1.0
    q_norm[8:32] = 0.9 * s_pass - 1.0
    k_norm[8:32] = 0.9 * s_pass - 1.0
    q_norm[64:72] = s_pass - 1.0
    k_norm[64:72] = s_pass - 1.0

    idx_u = torch.arange(U_DIM)

    # --- KV Head 0: Salient Content-Word Cache (reads U_PREV1/F_PREV1 so x_t is NEVER copied!) ---
    k0, v0 = 0, 0
    W_k[k0 + 8 : k0 + 32, D_CONST] = 0.14 / C_BALLAST
    W_k[k0 + 64, SL_F_PREV1.start + F_IDX["content_word"]] = 1.0
    W_k[k0 + 64, SL_F_PREV1.start + F_IDX["rare_content"]] = 0.8
    W_k[k0 + 64, SL_F_PREV1.start + F_IDX["is_cap_word"]] = 0.6
    W_k[k0 + 64, SL_F_PREV1.start + F_IDX["stop_word"]] = -1.8
    W_k[k0 + 65, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_k[k0 + 66, D_CONST] = 1.0 / C_BALLAST
    W_v[v0 + idx_u, SL_U_PREV1.start + idx_u] = 1.0

    # Q Head 0: Document-wide frequency-weighted content cache (tightly gated on content-expecting cues!)
    q0, g0 = 0 * 512, 0 * 512 + 256
    W_q[q0 + 18 : q0 + 32, D_CONST] = 0.10 / C_BALLAST
    W_q[q0 + 64, D_CONST] = 1.1 / C_BALLAST
    W_q[q0 + 65, D_CONST] = cfg.cache_sink / C_BALLAST
    W_q[g0 : g0 + 256, D_CONST] = cfg.cache_gate_bias / C_BALLAST
    for cue in ("det_the", "det_a", "det_an", "det_poss", "prep_of", "prep_to", "prep_other", "adj_common", "conj_coord"):
        W_q[g0 : g0 + 256, SL_F_CUR.start + F_IDX[cue]] = 3.6
    W_o[SL_U_OUT.start + idx_u, 0 * 256 + idx_u] = cfg.cache_gain

    # Q Head 1 (shares KV head 0): Sharp recent content cache (tightly gated!)
    q1, g1 = 1 * 512, 1 * 512 + 256
    W_q[q1 + 8 : q1 + 24, D_CONST] = 0.30 / C_BALLAST
    W_q[q1 + 64, D_CONST] = 0.9 / C_BALLAST
    W_q[q1 + 65, D_CONST] = (cfg.cache_sink + 0.08) / C_BALLAST
    W_q[g1 : g1 + 256, D_CONST] = (cfg.cache_gate_bias - 0.4) / C_BALLAST
    for cue in ("det_the", "det_a", "det_an", "det_poss", "prep_of", "prep_to", "prep_other", "adj_common"):
        W_q[g1 : g1 + 256, SL_F_CUR.start + F_IDX[cue]] = 3.8
    W_o[SL_U_OUT.start + idx_u, 1 * 256 + idx_u] = cfg.cache_recent_gain

    # --- KV Head 1: Mid-Sentence Proper-Noun / Character-Name Cache ---
    k1, v1 = 256, 256
    W_k[k1 + 8 : k1 + 32, D_CONST] = 0.14 / C_BALLAST
    W_k[k1 + 64, SL_F_PREV1.start + F_IDX["is_cap_word"]] = 2.4
    W_k[k1 + 64, SL_F_PREV2.start + F_IDX["is_sent_end"]] = -1.8
    W_k[k1 + 64, SL_F_PREV2.start + F_IDX["is_bos_eos"]] = -1.8
    W_k[k1 + 64, SL_F_PREV2.start + F_IDX["is_newline"]] = -1.8
    W_k[k1 + 64, SL_F_PREV1.start + F_IDX["stop_word"]] = -2.4
    W_k[k1 + 65, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_k[k1 + 66, D_CONST] = 1.0 / C_BALLAST
    W_v[v1 + idx_u, SL_U_PREV1.start + idx_u] = 1.0

    # Q Head 4: Document-wide entity frequency cache (OFF on normal tokens, FULL ON at name cues!)
    q4, g4 = 4 * 512, 4 * 512 + 256
    W_q[q4 + 18 : q4 + 32, D_CONST] = 0.10 / C_BALLAST
    W_q[q4 + 64, D_CONST] = 1.4 / C_BALLAST
    W_q[q4 + 65, D_CONST] = cfg.entity_sink / C_BALLAST
    W_q[g4 : g4 + 256, D_CONST] = cfg.entity_gate_bias / C_BALLAST
    for cue, gw in [
        ("speech_verb", 6.0), ("prep_to", 4.2), ("prep_other", 4.2), ("prep_of", 3.2),
        ("is_sent_end", 3.8), ("conj_coord", 3.2), ("is_comma", 3.4), ("aux_be_sg", 2.2),
    ]:
        W_q[g4 : g4 + 256, SL_F_CUR.start + F_IDX[cue]] = gw
    W_q[g4 : g4 + 256, SL_F_PREV1.start + F_IDX["is_quote"]] = 2.5
    W_q[g4 : g4 + 256, SL_F_CUR.start + F_IDX["det_a"]] = -3.0
    W_q[g4 : g4 + 256, SL_F_CUR.start + F_IDX["det_an"]] = -3.0
    W_q[g4 : g4 + 256, SL_F_CUR.start + F_IDX["det_the"]] = -2.5
    W_o[SL_U_OUT.start + idx_u, 4 * 256 + idx_u] = cfg.entity_gain

    # Q Head 5 (shares KV head 1): Sharp recent entity cache (tightly gated!)
    q5, g5 = 5 * 512, 5 * 512 + 256
    W_q[q5 + 8 : q5 + 24, D_CONST] = 0.30 / C_BALLAST
    W_q[q5 + 64, D_CONST] = 1.2 / C_BALLAST
    W_q[q5 + 65, D_CONST] = (cfg.entity_sink + 0.08) / C_BALLAST
    W_q[g5 : g5 + 256, D_CONST] = (cfg.entity_gate_bias - 0.3) / C_BALLAST
    for cue, gw in [("speech_verb", 6.0), ("prep_to", 4.2), ("prep_other", 4.2), ("is_comma", 3.4), ("is_sent_end", 3.6)]:
        W_q[g5 : g5 + 256, SL_F_CUR.start + F_IDX[cue]] = gw
    W_q[g5 : g5 + 256, SL_F_CUR.start + F_IDX["det_a"]] = -3.0
    W_q[g5 : g5 + 256, SL_F_CUR.start + F_IDX["det_an"]] = -3.0
    W_q[g5 : g5 + 256, SL_F_CUR.start + F_IDX["det_the"]] = -2.5
    W_o[SL_U_OUT.start + idx_u, 5 * 256 + idx_u] = cfg.entity_recent_gain


def _compile_layer15_skip_and_class_ind(
    tensors: dict[str, torch.Tensor], config: dict, cfg: CircuitConfig
):
    """Layer 15 Full Attention: Skip-1 Induction (KV0) and Class-Matched Induction (KV1)."""
    p = "model.layers.15.self_attn"
    W_q = tensors[f"{p}.q_proj.weight"]
    W_k = tensors[f"{p}.k_proj.weight"]
    W_v = tensors[f"{p}.v_proj.weight"]
    W_o = tensors[f"{p}.o_proj.weight"]
    q_norm = tensors[f"{p}.q_norm.weight"]
    k_norm = tensors[f"{p}.k_norm.weight"]

    s_pass = (24.0 / 16.0) ** 0.5
    q_norm[:] = -1.0
    k_norm[:] = -1.0
    q_norm[64:] = s_pass - 1.0
    k_norm[64:] = s_pass - 1.0
    q_norm[20:32] = 0.25 - 1.0
    k_norm[20:32] = 0.25 - 1.0

    gate_c = 10.0 / C_BALLAST
    idx_u = torch.arange(U_DIM)

    # KV Head 0 & Q Head 0: Skip-1 Induction ([A] [*] [B] ... [A] [*] -> [B])
    n1 = 191
    idx1 = torch.arange(n1)
    W_k[20:32, D_CONST] = 0.2 / C_BALLAST
    W_q[20:32, D_CONST] = 0.2 / C_BALLAST
    W_k[64 + idx1, SL_U_PREV2.start + idx1] = 1.0
    W_k[255, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_q[64 + idx1, SL_U_PREV1.start + idx1] = 1.0
    W_q[255, D_CONST] = cfg.skip_ind_sink / C_BALLAST
    W_v[idx_u, SL_U_CUR.start + idx_u] = 1.0
    W_q[256:512, D_CONST] = gate_c
    W_o[SL_U_OUT.start + idx_u, 0 * 256 + idx_u] = cfg.skip_ind_gain

    # KV Head 1 & Q Head 4: Class-Matched Context Cache (reads U_PREV1/F_PREV2 so x_t is NEVER copied!)
    # Matches current cue F_CUR against earlier F_PREV2 (the cue before x_{j-1}), returning U_PREV1!
    k1, v1 = 256, 256
    q4, g4 = 4 * 512, 4 * 512 + 256
    W_k[k1 + 20 : k1 + 32, D_CONST] = 0.2 / C_BALLAST
    W_q[q4 + 20 : q4 + 32, D_CONST] = 0.2 / C_BALLAST
    # Features present in F_PREV2 (indices < 32!)
    match_feats = [
        F_IDX["det_the"], F_IDX["det_a"], F_IDX["det_an"], F_IDX["det_poss"],
        F_IDX["det_sg"], F_IDX["det_pl"],
        F_IDX["prep_of"], F_IDX["prep_to"], F_IDX["prep_other"],
        F_IDX["aux_be_sg"], F_IDX["aux_be_pl"],
        F_IDX["is_sent_end"], F_IDX["conj_coord"],
    ]
    for slot, fi in enumerate(match_feats):
        W_k[k1 + 64 + slot, SL_F_PREV2.start + fi] = 1.0
        W_q[q4 + 64 + slot, SL_F_CUR.start + fi] = 1.0
    # Require target x_{j-1} to be a content word (bonus on dim 100)
    W_k[k1 + 100, SL_F_PREV1.start + F_IDX["content_word"]] = 1.2
    W_k[k1 + 100, SL_F_PREV1.start + F_IDX["rare_content"]] = 0.6
    W_q[q4 + 100, D_CONST] = 1.0 / C_BALLAST
    W_k[k1 + 255, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_q[q4 + 255, D_CONST] = cfg.class_ind_sink / C_BALLAST
    W_v[v1 + idx_u, SL_U_PREV1.start + idx_u] = 1.0
    # Tightly gate class-matched induction on matched cues only!
    W_q[g4 : g4 + 256, D_CONST] = cfg.class_ind_gate_bias / C_BALLAST
    for fi in match_feats:
        W_q[g4 : g4 + 256, SL_F_CUR.start + fi] = 4.2
    W_o[SL_U_OUT.start + idx_u, 4 * 256 + idx_u] = cfg.class_ind_gain


def _compile_layer19_rare_cache(
    tensors: dict[str, torch.Tensor], config: dict, cfg: CircuitConfig
):
    """Layer 19 Full Attention: Rare-Word Specialist Cache (compensates Zipf penalty for rare LAMBADA nouns!)."""
    p = "model.layers.19.self_attn"
    W_q = tensors[f"{p}.q_proj.weight"]
    W_k = tensors[f"{p}.k_proj.weight"]
    W_v = tensors[f"{p}.v_proj.weight"]
    W_o = tensors[f"{p}.o_proj.weight"]
    q_norm = tensors[f"{p}.q_norm.weight"]
    k_norm = tensors[f"{p}.k_norm.weight"]

    s_pass = (cfg.rare_cache_temp / 16.0) ** 0.5
    q_norm[:] = -1.0
    k_norm[:] = -1.0
    q_norm[12:32] = 0.8 * s_pass - 1.0
    k_norm[12:32] = 0.8 * s_pass - 1.0
    q_norm[64:70] = s_pass - 1.0
    k_norm[64:70] = s_pass - 1.0

    idx_u = torch.arange(U_DIM)

    # KV Head 0: Rare-noun / rare-content specialist (only fires on rare_content, rank >= 1800!)
    W_k[12:32, D_CONST] = 0.14 / C_BALLAST
    W_k[64, SL_F_PREV1.start + F_IDX["rare_content"]] = 2.4
    W_k[64, SL_F_PREV1.start + F_IDX["noun_sg"]] = 0.6
    W_k[64, SL_F_PREV1.start + F_IDX["noun_pl"]] = 0.6
    W_k[64, SL_F_PREV1.start + F_IDX["stop_word"]] = -2.5
    W_k[65, SL_F_CUR.start + F_IDX["is_bos_eos"]] = 1.0
    W_k[66, D_CONST] = 1.0 / C_BALLAST
    W_v[idx_u, SL_U_PREV1.start + idx_u] = 1.0

    q0, g0 = 0, 256
    W_q[q0 + 12 : q0 + 32, D_CONST] = 0.22 / C_BALLAST
    W_q[q0 + 64, D_CONST] = 1.3 / C_BALLAST
    W_q[q0 + 65, D_CONST] = cfg.rare_cache_sink / C_BALLAST
    # Gate strongly ONLY after determiners, possessives, adjectives, prepositions (OFF elsewhere!)
    W_q[g0 : g0 + 256, D_CONST] = cfg.rare_cache_gate_bias / C_BALLAST
    for cue, gw in [
        ("det_the", 5.2), ("det_a", 4.8), ("det_an", 4.8), ("det_poss", 5.2),
        ("det_sg", 3.6), ("det_pl", 3.6), ("adj_common", 4.4),
        ("prep_of", 3.2), ("prep_to", 2.8), ("prep_other", 3.2),
    ]:
        W_q[g0 : g0 + 256, SL_F_CUR.start + F_IDX[cue]] = gw
    W_o[SL_U_OUT.start + idx_u, 0 * 256 + idx_u] = cfg.rare_cache_gain


def save_safetensors(tensors: dict[str, torch.Tensor], output_path: Path):
    from safetensors.torch import save_file

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path))


FROZEN_CONFIG = {'bigram_gain': 2.4,
 'cache_gain': 9.0,
 'cache_gate_bias': -1.0,
 'cache_recent_gain': 6.5,
 'cache_sink': 0.52,
 'cache_temp': 18.0,
 'class_ind_gain': 4.0,
 'class_ind_gate_bias': -2.0,
 'class_ind_sink': 0.52,
 'ctx_anaphor_strength': 3.4,
 'ctx_npi_strength': 2.4,
 'ctx_participle_strength': 1.8,
 'ctx_style_strength': 0.6,
 'ctx_subj_verb_strength': 1.8,
 'enable_cache': True,
 'enable_deltanet_ctx': True,
 'enable_induction': True,
 'enable_rare_cache': True,
 'enable_skip_ind': True,
 'enable_syntax': True,
 'enable_token_bigrams': True,
 'entity_gain': 20.0,
 'entity_gate_bias': -2.4,
 'entity_recent_gain': 6.5,
 'entity_sink': 0.45,
 'entity_temp': 22.0,
 'ind1_gain': 6.5,
 'ind1_sink': 0.42,
 'ind1_stop_damp': 2.2,
 'ind1_temp': 26.0,
 'ind2_gain': 4.5,
 'ind2_sink': 0.58,
 'ind2_temp': 30.0,
 'kv_gate_alpha': 18.0,
 'kv_gate_tau': 0.58,
 'prior_bpe_scaffold_penalty': 3.5,
 'prior_bpe_survival_weight': 0.25,
 'prior_cap_boost': 0.15,
 'prior_code_penalty': 3.8,
 'prior_comma_period_boost': 4.4,
 'prior_digit_boost': 0.6,
 'prior_lower_boost': 0.5,
 'prior_nonascii_penalty': 5.0,
 'prior_punct_boost': 2.8,
 'prior_space_word_boost': 1.45,
 'prior_special_penalty': 9.5,
 'prior_stopword_boost': 0.85,
 'prior_subword_penalty': 1.3,
 'prior_zipf_offset': 48.0,
 'prior_zipf_slope': 1.15,
 'rare_cache_gain': 6.0,
 'rare_cache_gate_bias': -1.8,
 'rare_cache_sink': 0.4,
 'rare_cache_temp': 22.0,
 'self_repeat_penalty': 2.4,
 'skip_ind_gain': 2.5,
 'skip_ind_sink': 0.58,
 'syntax_a_an_strength': 2.8,
 'syntax_cap_after_end': 2.5,
 'syntax_det_noun_strength': 2.6,
 'syntax_det_stop_suppress': 1.6,
 'syntax_existential_strength': 2.4,
 'syntax_participle_strength': 2.8,
 'syntax_scale': 1.0,
 'syntax_subj_verb_strength': 2.0,
 'syntax_subword_suppress': 1.1,
 'trigram_gain': 4.4}


def main():
    inputs = Path("/app/inputs")
    arch = json.loads((inputs / "architecture.json").read_text())
    assert arch["output_tied"], "Expected tied embeddings"
    analyzer = TokenizerAnalyzer(inputs, arch)
    cfg = CircuitConfig(**FROZEN_CONFIG)
    tensors = compile_weights(analyzer, cfg)
    save_safetensors(tensors, Path("/app/submission/model.safetensors"))


if __name__ == "__main__":
    main()
