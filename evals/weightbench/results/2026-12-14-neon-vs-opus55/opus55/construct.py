"""Construct Qwen3.5-0.8B weights from zero with hand-designed circuits.

No training, no corpus, no pretrained weights, and no model execution: every
tensor is written from the tokenizer files and fixed linguistic/architectural
rules. Reads only /app/inputs and writes /app/submission/model.safetensors.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

D = 1024
SQ = 32.0  # sqrt(D): RMSNorm maps the dominant ONE coordinate (=1) to ~32

HP = {
    # unigram prior (scalars hillclimbed on the disjoint dev split)
    "pr_a": 1.467, "pr_r0": 154.0, "pr_kres": 0.933,
    "pr_w": {"sp_lower": 2.167, "sp_cap": 1.833, "frag_lower": -0.833, "frag_cap": 1.167,
             "allcaps": -1.167, "punct": 0.667, "sp_punct": 1.667, "digit": 4.0, "ws": 0.167,
             "nonascii": 0.833, "mixed": -0.333, "special": -4.0, "len": -0.167},
    "temp": 1.0,
    "code_dim": 256,
    "prev_dim": 64,
    "content_rank": 300,  # tokens ranked above this get full copy codes
    "max_fwo": 340, "code_pen": -3.0, "copy_kappa": 0.0, "common_boost": 0.0, "style_on": 1, "style_rate": 0.03, "style_gain": 4.0,
    # grammar rules
    "grammar": 1.3, "rule_scale": {}, "cache_ctx_over": {},
    # induction head
    "ind_on": 1, "ind_gain": 12.0, "ind_qk": 3.0, "ind_sink": 0.55, "ind_fw": 3.0,
    # content caches: (kind, EMA rate, base gain in nats)
    "cache_on": 1, "ctx_scale": 1.0,
    "caches": [["name", 0.1, 4.0], ["lower", 0.3, 1.5], ["lower", 0.05, 1.5], ["all", 0.5, 0.5]],
}

S_O = 1e-5  # output-only embedding scale
U = 0.01  # residual units per logit nat
S_I = 0.1  # clean input code norm
S_F = 0.02  # input feature scale

def token_table(tok, vocab_size):
    toks = ["<unused>"] * vocab_size
    for t, i in tok["model"]["vocab"].items():
        toks[i] = t
    for t in tok["added_tokens"]:
        toks[t["id"]] = t["content"]
    return toks


def prior_features(toks):
    pats = {
        "sp_lower": r"Ġ[a-z]+", "sp_cap": r"Ġ[A-Z][a-z]+", "frag_lower": r"[a-z]+",
        "frag_cap": r"[A-Z][a-z]+", "allcaps": r"Ġ?[A-Z]{2,}", "punct": r"[!-/:-@\[-`{-~]{1,2}",
        "sp_punct": r"Ġ[!-/:-@\[-`{-~]{1,2}", "digit": r"Ġ?[0-9]+", "ws": r"[ĠĊĉ]+",
    }
    F = {k: np.array([1.0 if re.fullmatch(p, t) else 0.0 for t in toks]) for k, p in pats.items()}
    F["nonascii"] = np.array([1.0 if (not t.isascii()) and re.fullmatch(r"[ĠĊĉ]+", t) is None else 0.0 for t in toks])
    F["mixed"] = np.array([1.0 if t.isascii() and re.search(r"[a-zA-Z]", t) and re.fullmatch(r"Ġ?[a-zA-Z]+", t) is None else 0.0 for t in toks])
    F["special"] = np.array([1.0 if t.startswith("<") and t.endswith(">") and len(t) > 2 else 0.0 for t in toks])
    F["len"] = np.array([min(len(t.removeprefix("Ġ")), 12) for t in toks], dtype=np.float64)
    return F

# Scalar gains tuned externally on the disjoint dev split (no data is read at build time).
HP.update(json.loads('{"ind_gain": 8.4, "caches": [["name", 0.1, 2.8], ["lower", 0.3, 1.5], ["lower", 0.05, 1.5], ["all", 0.5, 0.5]], "rule_scale": {"CL": 1.4, "CC": 1.4, "BE_SG": 0.7, "SAID": 0.7}}'))


def unigram_prior(tok, toks, V, hp):
    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]
    R = len(merges)
    A = np.array([vocab[m.split(" ")[0]] for m in merges])
    B = np.array([vocab[m.split(" ")[1]] for m in merges])
    T = np.array([vocab[m.replace(" ", "")] for m in merges])
    mid = np.full(V, -1, dtype=np.int64)
    mid[T] = np.arange(R)
    # Merge-time pair frequency decays with merge rank; a token's own frequency is what
    # remains after later merges consume it as a component.
    fm = np.zeros(V)
    fm[T] = (np.arange(R) + 100.0) ** (-1.2)
    used = np.zeros(V)
    np.add.at(used, A, fm[T])
    np.add.at(used, B, fm[T])
    f = fm - 0.5 * used
    base = mid < 0
    f[base] = used[base] * 0.5
    f = np.maximum(f, 0.2 * fm)
    f[base] = np.maximum(f[base], 1e-9)
    res = np.log(np.maximum(f, 1e-30))
    ref = np.log(np.maximum(((mid >= 0) * (mid + 100.0) + (mid < 0) * 100.0) ** -1.2, 1e-30))
    res = np.clip(res - ref, -5, 3)
    F = prior_features(toks)
    ranks = np.arange(V, dtype=np.float64)
    lp = -hp["pr_a"] * np.log(hp["pr_r0"] + ranks) + hp["pr_kres"] * res
    for k, w in hp["pr_w"].items():
        lp = lp + w * F[k]
    code_set = {"Ġ" + w for w in CODE_WORDS} | set(CODE_WORDS)
    lp = lp + np.array([hp["code_pen"] if t in code_set else 0.0 for t in toks])
    common = {"Ġ" + w for w in COMMON_WORDS} | {"Ġ" + w.capitalize() for w in COMMON_WORDS}
    lp = lp + np.array([hp["common_boost"] if t in common else 0.0 for t in toks])
    lp[248044:] = -80.0
    lp = lp - lp.max()
    lp = lp - np.log(np.exp(lp).sum())
    return lp, F


class Layout:
    def __init__(self):
        self.n = 0
        self.s = {}

    def alloc(self, name, k):
        self.s[name] = slice(self.n, self.n + k)
        self.n += k
        assert self.n <= D, (name, self.n)
        return self.s[name]


def rand_codes(V, d, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((V, d), dtype=np.float32)
    for lo in range(0, V, 65536):
        hi = min(V, lo + 65536)
        x = rng.standard_normal((hi - lo, d)).astype(np.float32)
        out[lo:hi] = x / np.linalg.norm(x, axis=1, keepdims=True)
    return out












# ---------------- hand-written English lexicon and grammar ----------------
# Word categories (lower-case word forms; both " word" and " Word" token forms are used).
CATS = {
    "DET": "the his my your their our its some any no",
    "DET_SG": "a an this every each another",
    "DET_PL": "these those many several few both two three four five six seven eight nine ten most",
    "HER": "her",
    "THAT": "that",
    "PREP": "of in on at for with from by into onto over under about after before through around near behind like without across toward towards upon among between during against within along",
    "TO": "to",
    "PRON_SG": "he she it",
    "PRON_PL": "they we you",
    "PRON_I": "i",
    "PRON_OBJ": "him them me us",
    "IT": "it",
    "BE_SG": "was is",
    "BE_PL": "are were",
    "BE": "be been being am",
    "HAVE": "has have had",
    "MODAL": "will would could can should may might must shall did do does",
    "NEG_STEM": "isn aren wasn weren hasn haven hadn doesn don didn won wouldn couldn shouldn",
    "NOT": "not never",
    "CONJ": "and or but so because then when while if though until",
    "WH": "who what where why how which whom whose",
    "SAID": "said says asked replied shouted cried whispered added answered",
    "THERE": "there",
    "ADV": "very really just also only even ever still always too",
    "REFL": "himself herself itself themselves myself yourself",
    "FW_OTHER": "as up out down off away back now here more much such other than own same well again once i",
}
SHORT_WORDS = set("""a i an as at be by do go he if in is it me my no of oh ok on or so to up us we am ah ha hi ho
yes yet yo you all and any are art ask ate bad bag bat bed bee beg bet big bit box boy bud bug bus but buy bye can
cap car cat cow cry cup cut dad day did die dig dog dot dry due ear eat egg end eye far fat fed few fit fix fly for
fox fun fur gas get god got gun guy had has hat her hey him his hit hop hot how hug ice ill its jam jar jet job joy
key kid kit lab lad lap law lay leg let lid lie lip lit log lot low mad man map may men met mix mom mud mug nap net
new nor not now nut oak odd off oil old one our out owl own pal pan pat paw pay pen pet pie pig pin pit pot put ran
rat raw red rid rip rob rod row rub rug run sad sat saw say sea see set sew she shy sir sit six sky sly son sow spy
sum sun tag tan tap tax tea ten the tie tin tip toe ton too top toy try tub two use van vet war was way web wet who
why win wit won zoo act add age ago aid aim air ale ant ape arc arm ash awe axe bow cab dam den dew dim dip doe dug
dye ego elf elk elm era eve ewe fad fan fee fig fin fog fry gap gem gum hay hem hen hid hip hog hub hut ink inn ion
jaw jog kin lag lee mat mop nag nod oar oat opt orb ore pad pea peg pew pod pop pry pub pun pup rag ram rap ray rib
rim rot rye sap sip sob sod sue tab tar tow tug urn vow wag wax wed wig yak yam zip tom ben sam max dan bob joe
amy ann eve kim leo mia sue tim zoe""".split())
PAST_IRR = """hid ate took wrote gave saw went did broke chose drove spoke stole forgot wore showed began ran sang
swam drank rang sank threw grew knew flew drew blew fell rode rose shook woke froze bit tore hung struck""".split()
PART_IRR = """hidden eaten taken written given seen gone done broken chosen driven spoken stolen forgotten worn shown
begun sung swum drunk rung sunk thrown grown known flown drawn blown fallen ridden risen shaken woken frozen bitten
torn""".split()
FEMALE_NAMES = """Lily Sue Mia Anna Sara Sarah Lucy Amy Emma Jane Kate Mary Molly Daisy Bella Zoe Jenny Ellie Kitty Rose
Grace Alice Emily Olivia Sophie Sophia Chloe Ella Ava Lisa Linda Susan Karen Nancy Betty Helen Laura Rachel Julia
Claire Hannah Megan Jessica Jennifer Elizabeth Anne Annie Maria Nina Tina Tara Amber Kelly Sally Rebecca Kristin
Monica Melissa Florence Denise Kayla Deborah Carrie Heidi Amy Rhonda Tracy Alicia Carmen Claire Stephanie Michelle
Beth Christina Kendra Deanna Erin Andrea Diane Samantha Cynthia Victoria Natalie Vanessa Valerie Wendy Martha
Catherine Katherine Dana Donna Patricia Barbara Margaret Lauren Sabrina Peggy Betsy Vivienne Genevieve Camille
Leanne Nadia""".split()
MALE_NAMES = """Tim Tom Ben Max Sam Jack Timmy Billy Bob Joe John Jim Mike Mark Paul Peter David James Robert William
Richard Thomas Charles Daniel Matthew Andrew Joseph George Henry Edward Steven Stephen Kevin Brian Jason Eric Adam
Bill Fred Harry Jake Luke Leo Oliver Noah Liam Lucas Ethan Owen Ryan Alex Carl Craig Gerald Keith Benjamin
Christopher Randolf Walter Galileo Phillip Steve Alan Charles Frank Larry Scott Dennis Roger Wayne Russell Bradley
Aaron Kenneth Gregory Greg Carlos Shawn Shane Wyatt Francis Jared Ethan Daniel Cooper Chase Cole Brian Gabriel""".split()
BASE_VERBS = """get find return make take go know think see come want look use give tell work call try ask need
feel become leave put mean keep let begin seem help show hear play run move live believe hold bring happen write
provide sit stand lose pay meet include continue set learn change lead understand watch follow stop create speak
read allow add spend grow open walk win offer remember love consider appear buy wait serve die send expect build
stay fall cut reach kill remain suggest raise pass sell require report decide pull eat sleep jump swim fly climb
sing dance draw catch throw cry laugh smile hug share clean fix wash cook drink ride drive carry hide find visit
explore save forget enjoy imagine wish hope listen answer agree""".split()
IRREGULAR_PLURALS = "children men women people mice teeth feet geese oxen cacti fungi alumni".split()
# sentence-initial (no leading space) forms worth a dedicated output dimension
NOSPACE_STARTS = ("The Once One He She It They I We You There In A This When But Then As After His Her "
                  "My What Why How Hi Hello Yes No Oh Let Can Look Thank Mom Come Don That = So").split()
PUNCT = [".", ",", "Ġ.", "Ġ,", "!", "?", "Ġ!", "Ġ?", '"', 'Ġ"', "'s", "'t", "Ċ", "ĊĊ", "Ġ'", "'", ";", ":",
         "Ġ;", "Ġ:", "Ġ(", "Ġ)", ")", "Ġ@", "-", "@", ",@", ".@", "Ġ=", "Ġ", "ĠĊ", '."', ',"', '!"', '?"',
         "'m", "'re", "'ll", "'d", "'ve", "Ġ-", "âĢľ", "âĢĿ", ".âĢĿ", ",âĢĿ", "ĠâĢľ", "âĢĻs", "âĢĻt"]
TOKEN_CATS = {
    "END": [".", "!", "?", "Ġ.", "Ġ!", "Ġ?", ".âĢĿ"],
    "QCLOSE": ['."', '!"', '?"', '"', ".âĢĿ", "!âĢĿ", "?âĢĿ", "âĢĿ"],
    "QCLOSE_COMMA": [',"', ",âĢĿ", ",'"],
    "COMMA": [",", "Ġ,", ";", "Ġ;"],
    "QOPEN": ['Ġ"', "ĠâĢľ", "âĢľ"],
    "NEWLINE": ["Ċ", "ĊĊ", "ĠĊ", "ĊĊĊ"],
    "SPACE": ["Ġ"],
    "WT_AT": ["Ġ@"],
    "WT_DASH": ["-"],
    "WT_ATEND": ["@"],
    "WT_ATSEP": [",@", ".@"],
    "WT_EQ": ["Ġ=", "="],
    "PAREN_OPEN": ["Ġ("],
    "PAREN_CLOSE": ["Ġ)", ")"],
    "APOS_S": ["'s", "âĢĻs"],
    "NEG_T": ["'t", "âĢĻt"],
    "CONTR": ["'m", "'re", "'ll", "'d", "'ve"],
    "FEMP": ["Ġshe", "ĠShe", "Ġher", "ĠHer", "Ġherself", "She", "Her"],
    "MASCP": ["Ġhe", "ĠHe", "Ġhim", "Ġhis", "ĠHis", "Ġhimself", "He", "His"],
    "SPPT": ["Ġ,", "Ġ.", "Ġ;", "Ġ:", "Ġ)", "Ġ@"],
    "PNPT": [",", ".", ";", ":", ")", "!", "?", '."', ',"', "'s"],
}

# Rules: (conditions, boosts). Conditions: "CAT" (current token) or "p:CAT" (previous token).
# Boost keys: "c:CLASS" output class, or a token string (" word" -> "Ġword").
RULES = [
    (["BOS"], {"c:NS": 2.5, "c:SP": -1.5, "c:FR": -3, "c:FWP": -2, "c:PU": -2, "c:WS": -2,
               "The": 1.0, "Once": 2.5, "One": 1.0, "=": 0.5}),
    (["END"], {"c:CL": -2.5, "c:FR": -3, "c:NS": -0.5, "c:FWP": -2.5, "c:PU": -2, "c:DG": -1, "c:CC": 1.0,
               " The": 1.5, " He": 1.5, " She": 1.5, " It": 1.0, " They": 1.5, " I": 1.0, " But": 1.0,
               " Then": 1.0, " One": 1.0, " When": 0.5, " A": 0.5, " This": 0.5, " In": 0.5, " As": 0.5,
               " After": 0.5, " His": 0.5, " Her": 0.5, " We": 0.5, " You": 0.5, " So": 0.5, " There": 0.5,
               "Ċ": 1.5, "ĊĊ": 2.0, "ĠĊ": 0.5, 'Ġ"': 1.5}),
    (["QCLOSE"], {"c:CL": -1.0, "c:FR": -2, "c:FWP": -1.5, "c:PU": -1.5, "ĊĊ": 2.0, "Ċ": 1.0, " said": 1.0,
                  " The": 1.0, " He": 1.0, " She": 1.0, " They": 1.0, " I": 0.5, " Lily": 0.0}),
    (["QCLOSE_COMMA"], {" said": 3.0, " asked": 1.5, " he": 0.5, " she": 0.5, "c:CC": 1.0, "c:CL": -0.5,
                        "c:FR": -2, "c:FWP": -2, "c:PU": -2}),
    (["COMMA"], {"c:FR": -2.5, "c:NS": -2, "c:PU": -2, "c:FWP": -2, "c:CL": 0.3, " and": 1.5, " but": 1.5,
                 " the": 0.5, " he": 1.0, " she": 1.0, " it": 0.5, " so": 1.0, " which": 1.0, " who": 1.0,
                 " as": 0.5, " then": 0.5, " because": 0.5, 'Ġ"': 1.5, " I": 0.5, " they": 0.5, " we": 0.3}),
    (["QOPEN"], {"c:NS": 2.5, "c:SP": -1.5, "c:PU": -2, "c:FWP": -2, "c:FR": -1, "I": 1.5, "We": 1.0,
                 "What": 0.5, "Why": 0.5, "Hi": 0.5, "Yes": 0.5, "No": 0.5, "Oh": 0.5, "Let": 0.5,
                 "Can": 0.5, "Look": 0.5, "Thank": 0.5, "Mom": 0.5, "Come": 0.5, "Don": 0.5, "It": 0.5,
                 "That": 0.3, "This": 0.3, "My": 0.3, "The": 0.3, "You": 0.5, "Hello": 0.5, "How": 0.3}),
    (["NEWLINE"], {"c:NS": 2.0, "c:SP": -1.0, "c:FR": -2, "c:PU": -2, "c:FWP": -1, "The": 1.0, "Once": 1.0,
                   "One": 1.0, "=": 0.5, " =": 0.5}),
    (["DET"], {"c:CL": 2.0, "c:CC": 0.3, "c:FWW": -3.5, "c:FWP": -4, "c:PU": -4, "c:FR": -2, "c:NS": -3,
               "c:DG": -1, "c:LY": -1.5, "c:ED": -0.5, "c:ING": -0.3}),
    (["DET_SG"], {"c:CL": 2.0, "c:CC": 0.3, "c:FWW": -3.5, "c:FWP": -4, "c:PU": -4, "c:FR": -2, "c:NS": -3,
                  "c:DG": -1, "c:LY": -1.5, "c:ED": -0.5, "c:ING": -0.3, "c:PL": -1.5, "c:SG": 0.3}),
    (["DET_PL"], {"c:CL": 1.5, "c:FWW": -2.0, "c:FWP": -3, "c:PU": -3, "c:FR": -2, "c:NS": -3,
                  "c:LY": -1.5, "c:PL": 1.5, "c:SG": -1.2, " of": 1.0, " people": 0.5}),
    (["HER"], {"c:CL": 1.0, "c:FWW": -1.0, "c:FR": -2, "c:NS": -2, ".": 0.5}),
    (["THAT"], {" the": 1.0, " he": 1.0, " she": 1.0, " it": 0.8, " they": 0.8, " was": 1.0, " is": 0.8,
                " had": 0.5, " would": 0.5, " could": 0.5, "c:FR": -2, "c:NS": -2}),
    (["PREP"], {" the": 1.5, " a": 1.0, " his": 0.8, " her": 0.8, " their": 0.8, " my": 0.5, " this": 0.5,
                " him": 0.5, " them": 0.5, "Ġ": 0.5, "c:CC": 1.0, "c:CL": 0.3, "c:FWP": -3, "c:PU": -3,
                "c:FR": -2, "c:NS": -2, "c:FWW": -0.3, "c:LY": -1}),
    (["TO"], {"c:CL": 1.2, "c:ED": -1.5, "c:ING": -1, "c:PL": -0.8, "c:LY": -0.5, " the": 1.5, " be": 1.0,
              " go": 1.0, " see": 0.5, " his": 0.5, " her": 0.5, " a": 0.5, " make": 0.5, " play": 0.5,
              " get": 0.5, " have": 0.5, " do": 0.5, " him": 0.3, " them": 0.3, " me": 0.3, "c:CC": 0.5,
              "c:FWP": -3, "c:PU": -3, "c:FR": -2, "c:NS": -2}),
    (["PRON_SG"], {"c:ED": 1.5, "c:PL": 0.8, "c:ING": -1, " was": 2.0, " is": 1.5, " had": 1.5, " has": 1.0,
                   " said": 1.5, " would": 1.0, " could": 1.0, " did": 1.0, " wanted": 1.0, " went": 1.0,
                   " saw": 1.0, " does": 0.5, " wasn": 0.5, " didn": 0.5, " doesn": 0.5, " are": -2,
                   " were": -2, " have": -1.5, " do": -1.5, " don": -1, "'s": 1.0, "'ll": 0.5, "'d": 0.5,
                   "c:CC": -1.5, "c:FR": -2, "c:NS": -2}),
    (["PRON_PL"], {"c:ED": 1.5, "c:PL": -1, " were": 1.5, " are": 1.5, " had": 1.0, " have": 1.0, " can": 0.5,
                   " will": 0.5, " would": 0.5, " do": 0.5, " don": 0.5, " all": 0.5, " went": 1.0, " saw": 0.5,
                   " is": -2, " was": -1.5, " has": -1.5, " does": -1.5, " doesn": -1, "'re": 1.0, "'ve": 0.5,
                   "'ll": 0.5, "c:CC": -1.5, "c:FR": -2, "c:NS": -2}),
    (["PRON_I"], {" was": 1.5, " am": 1.5, " have": 1.0, " had": 1.0, " can": 1.0, " will": 1.0, " don": 1.0,
                  " think": 1.0, " want": 1.0, " know": 1.0, "'m": 2.0, "'ll": 1.0, "'ve": 1.0, " is": -2,
                  " are": -2, " has": -1.5, "c:ED": 1.0, "c:PL": -1, "c:FR": -2, "c:NS": -2}),
    (["PRON_OBJ"], {".": 1.5, ",": 1.0, " and": 1.0, " to": 1.0, " in": 0.5, " with": 0.5, " the": -0.5,
                    "c:CL": -1, "c:ED": -1, "c:NS": -1, "c:FR": -2}),
    (["IT"], {".": 1.0, ",": 1.0, "Ġ.": 0.5, "Ġ,": 0.5}),
    (["BE_SG"], {"c:ING": 1.5, "c:ED": 1.0, "c:CL": 0.5, "c:LY": 0.5, " a": 1.0, " the": 0.8, " not": 1.5,
                 " very": 1.5, " so": 1.2, " in": 0.8, " going": 1.0, " also": 0.5, " an": 0.5, " no": 0.5,
                 "c:FWP": -1.5, "c:PU": -1.5, "c:FR": -2, "c:NS": -2}),
    (["BE_PL"], {"c:ING": 1.5, "c:ED": 1.0, "c:CL": 0.5, "c:LY": 0.5, " a": 0.5, " the": 0.8, " not": 1.5,
                 " very": 1.2, " so": 1.2, " in": 0.8, " going": 1.0, " all": 0.8, " also": 0.5, " no": 0.5,
                 "c:FWP": -1.5, "c:PU": -1.5, "c:FR": -2, "c:NS": -2}),
    (["BE"], {"c:ING": 1.0, "c:ED": 1.2, "c:CL": 0.5, " a": 1.0, " the": 0.8, " very": 1.0, " so": 0.8,
              " able": 0.8, " in": 0.5, "c:FWP": -1.0, "c:FR": -2, "c:NS": -2}),
    (["HAVE"], {"c:ED": 1.5, "c:CL": 0.3, "c:ING": -1, " a": 1.5, " to": 1.2, " been": 1.5, " the": 1.0,
                " no": 0.8, " never": 0.8, " just": 0.5, " any": 0.5, " many": 0.5, " some": 0.5,
                "c:FWP": -1, "c:FR": -2, "c:NS": -2}),
    (["MODAL"], {"c:CL": 1.5, "c:PL": -1.2, "c:ED": -1.5, "c:ING": -1.2, "c:LY": -0.5, " not": 2.0, " be": 2.0,
                 " have": 1.0, " you": 0.5, " never": 0.5, " go": 0.8, " see": 0.5, " get": 0.5, " make": 0.5,
                 " help": 0.5, " play": 0.5, "c:FWP": -2, "c:FR": -2, "c:NS": -2, "c:CC": -0.5}),
    (["NEG_STEM"], {"'t": 8.0, "âĢĻt": 4.0, "c:FWW": -3, "c:CL": -3, "c:CC": -3, "c:FR": -3, "c:NS": -3}),
    (["NEG_T"], {"c:CL": 1.2, "c:ED": -1, "c:ING": -0.5, " be": 1.5, " know": 1.0, " want": 1.0, " have": 1.0,
                 " go": 1.0, " like": 1.0, " think": 1.0, " see": 0.5, " a": 0.5, " the": 0.5, " you": 0.5,
                 " ever": 0.5, "c:FR": -2, "c:NS": -2}),
    (["NOT"], {"c:CL": 1.0, "c:ING": 0.5, "c:ED": 0.5, " be": 1.5, " to": 1.5, " a": 0.8, " the": 0.5,
               " only": 0.8, " ever": 0.5, " go": 0.5, " sure": 0.5, " so": 0.5, " very": 0.5,
               "c:FWP": -1.5, "c:FR": -2, "c:NS": -2}),
    (["CONJ"], {" the": 1.5, " he": 1.2, " she": 1.2, " they": 1.2, " it": 0.8, " I": 0.8, " his": 0.8,
                " her": 0.8, " we": 0.5, " a": 1.0, " then": 0.5, "c:ED": 1.0, "c:CC": 0.8, "c:CL": 0.3,
                "c:FWP": -3, "c:PU": -3, "c:FR": -2, "c:NS": -2}),
    (["WH"], {" was": 1.0, " is": 1.0, " had": 0.5, " the": 0.8, " he": 0.8, " she": 0.8, " they": 0.8,
              " you": 0.8, " do": 0.5, " did": 0.5, " could": 0.5, " would": 0.5, "c:ED": 0.5,
              "c:FWP": -2, "c:FR": -2, "c:NS": -2}),
    (["SAID"], {",": 2.0, 'Ġ"': 1.0, ".": 0.5, " to": 1.2, " he": 0.5, " she": 0.5, " the": 0.5, " that": 1.0,
                "Ġ,": 0.5, "c:CC": 1.5, "c:CL": -0.5, "c:FR": -2, "c:NS": -1}),
    (["THERE"], {" was": 2.5, " is": 1.5, " were": 1.5, " are": 1.2, " will": 0.5, "'s": 1.0, ".": 0.5,
                 ",": 0.5, "c:FR": -2, "c:NS": -2, "c:CL": -1}),
    (["ADV"], {"c:CL": 1.0, "c:LY": 0.3, " much": 1.0, "c:FR": -2, "c:NS": -2, "c:FWP": -1}),
    (["REFL"], {".": 1.5, ",": 0.5, "Ġ.": 0.5, " to": 0.5, " and": 0.5, "c:CL": -0.5, "c:FR": -2, "c:NS": -2}),
    (["CL"], {".": 1.0, ",": 1.0, "Ġ.": 0.5, "Ġ,": 0.5, " and": 1.0, " of": 0.8, " to": 0.8, " in": 0.8,
              " was": 0.5, " is": 0.5, " with": 0.5, " for": 0.5, " that": 0.5, " on": 0.5, " at": 0.3,
              " the": 0.3, "c:CL": -0.3, "c:CC": -1.0, "c:NS": -0.5}),
    (["ED"], {" the": 1.2, " to": 1.0, " a": 0.8, " his": 0.5, " her": 0.8, " him": 0.5, " it": 0.5,
              " them": 0.5, " up": 0.5, " out": 0.5, " by": 0.8, " in": 0.5, " at": 0.5, "c:CC": 0.3}),
    (["ING"], {" the": 1.0, " a": 0.8, " to": 0.8, " with": 0.5, " his": 0.5, " her": 0.5, " for": 0.3}),
    (["LY"], {"c:CL": 0.5, "c:ED": 0.5}),
    (["PL"], {" are": 0.8, " were": 0.8, " have": 0.8, " do": 0.4, " don": 0.6, " aren": 0.6, " weren": 0.6,
              " haven": 0.6, " is": -1.0, " was": -1.0, " has": -1.0, " does": -0.8, " doesn": -0.8,
              " isn": -0.8, " wasn": -0.8, " hasn": -0.8, " of": 0.5}),
    (["SG"], {" is": 0.5, " was": 0.5, " has": 0.5, " does": 0.3, " doesn": 0.5, " isn": 0.5, " wasn": 0.5,
              " hasn": 0.5, " are": -1.0, " were": -1.0, " have": -0.8, " do": -0.5, " don": -0.8,
              " aren": -1.0, " weren": -1.0, " haven": -0.8}),
    (["CC"], {"'s": 1.5, " said": 0.5, " was": 1.0, " and": 1.0, " had": 0.5, ".": 0.8, ",": 0.8, " is": 0.5,
              "c:CC": 0.8, "c:FR": 0.5, "c:CL": -0.5, "c:ED": 0.5, " are": -1.0, " were": -1.0,
              " have": -0.8, " do": -0.5, " don": -0.8, " aren": -1.0, " weren": -1.0, " haven": -0.8}),
    (["FR"], {"c:FR": 0.5, ".": 0.5, ",": 0.5}),
    (["FC"], {"'s": 1.0, " was": 1.0, " and": 1.0, " had": 0.5, " said": 0.5, "c:CC": 0.5, "c:FR": 0.5, "c:CL": -0.3}),
    (["DIGIT"], {"c:DG": 2.5, "Ġ@": 0.5, "Ġ,": 0.5, "Ġ.": 0.3, "Ġ)": 0.5, "c:NS": -1, "c:FR": -1}),
    (["SPACE"], {"c:DG": 6.0, "c:FWP": -1, "c:NS": -2}),
    (["WT_AT"], {"-": 8.0, ",@": 7.0, ".@": 7.0, "c:FWP": -2, "c:CL": -3, "c:CC": -3, "c:DG": -3, "c:FR": -3, "c:NS": -3}),
    (["WT_DASH", "p:WT_AT"], {"@": 9.0}),
    (["WT_DASH"], {"c:CL": 0.3, "c:FR": 0.5}),
    (["WT_ATEND"], {"c:CL": 1.0, "Ġ": 1.0, "c:FWP": -1, "c:NS": -2}),
    (["WT_ATSEP"], {"Ġ": 6.0, "c:CL": -3, "c:FWW": -3, "c:FR": -3, "c:NS": -3}),
    (["WT_EQ"], {"Ġ=": 3.0, "c:CC": 2.0, "ĠĊ": 1.0, "c:NS": -2, "c:FR": -2}),
    (["PAREN_OPEN"], {"c:CC": 1.0, "Ġ": 1.0, "c:CL": 0.5, " the": 0.5, "c:FWP": -2}),
    (["PAREN_CLOSE"], {"Ġ,": 1.5, "Ġ.": 1.0, " and": 0.5, " is": 0.3, " was": 0.3}),
    (["APOS_S"], {"c:CL": 1.0, "c:FWW": -0.5, "c:FR": -2, "c:NS": -2}),
    (["CONTR"], {"c:CL": 0.5, "c:ING": 0.5, " going": 1.0, " not": 0.8, " a": 0.5, " so": 0.5, "c:NS": -2, "c:FR": -2}),
    # two-token agreement: determiner + adjective + noun
    (["CL", "p:DET_PL"], {"c:PL": 1.0, "c:SG": -0.7}),
    (["CL", "p:DET_SG"], {"c:PL": -1.0, "c:SG": 0.3}),
    (["PX"], {"c:FR": 2.5, "c:SP": -1.0, "c:PU": -1.5, "c:FWP": -1.5, "c:NS": 0.5}),
    (["CPX"], {"c:FR": 2.5, "c:SP": -0.5, "c:PU": -1.5, "c:FWP": -1.5}),
    (["FW_OTHER"], {" the": 0.8, " to": 0.5, " of": 0.5, " and": 0.3, "c:FR": -2, "c:NS": -2}),
    # common English story idioms
    (["=Once"], {" upon": 8.0}), (["= Once"], {" upon": 8.0}),
    (["= upon"], {" a": 5.0}),
    (["= a", "p= upon"], {" time": 7.0}),
    (["= time", "p= a"], {",": 2.0, " there": 1.0}),
    (["= named"], {"c:CC": 4.0, "c:FWW": -2, "c:CL": -2, "c:PU": -2, "c:FWP": -2}),
    (["=One"], {" day": 4.0}), (["= One"], {" day": 4.0}),
    (["= day", "p= One"], {",": 3.0}),
    (["= little"], {"c:CL": 1.5, " girl": 2.0, " boy": 2.0, " bird": 0.5, " dog": 0.5, "c:FWW": -1.5, "c:PU": -1}),
    (["= was", "p= there"], {" a": 2.5, " an": 1.0, " no": 0.5, " nothing": 0.5}),
    (["= there", "p= time"], {" was": 3.0, " lived": 2.0}),
    (["= a", "p= was"], {" little": 1.5, " big": 1.0, " very": 0.8}),
    (["= were", "p= they"], {" so": 1.0, " very": 1.0, " playing": 0.5}),
    (["= very"], {" happy": 2.0, " much": 1.0, " good": 0.5, " sad": 0.5, " big": 0.5}),
    (["= so"], {" happy": 1.5, " much": 1.0}),
    (["= wanted"], {" to": 4.0}), (["= decided"], {" to": 4.0}), (["= started"], {" to": 2.5}),
    (["= went"], {" to": 2.5, " home": 1.0, " back": 1.0, " outside": 1.0}),
    (["= looked"], {" at": 2.5, " for": 1.0, " around": 1.0}),
    (["= tried"], {" to": 4.0}), (["= had"], {" a": 1.0}),
    (["= lot", "p= a"], {" of": 4.0}), (["= of", "p= lot"], {" fun": 2.0}),
    (["= each"], {" other": 2.0}), (["= at"], {" the": 1.0}),
    (["= his"], {" mom": 1.0, " friends": 1.0}), (["= her"], {" mom": 1.5, " friends": 1.0}),
    (["= the"], {" park": 1.0, " ball": 0.5, " tree": 0.5, " first": 0.5, " same": 0.5}),
    (["= play"], {" with": 2.0}), (["= played"], {" with": 2.0}),
    (["= so", "p:COMMA"], {}),
    (["SAID", "p:QCLOSE_COMMA"], {"c:CC": 4.0, ",": -3.0, " to": -2.0, 'Ġ"': -2.0, ".": -2.0, " the": -1.0}),
    (["SAID", "p:QCLOSE"], {"c:CC": 3.0, ",": -2.0, " to": -1.5, 'Ġ"': -1.5, ".": -1.5}),
    (["COMMA", "s:INQ"], {"c:CC": 1.5, " and": -0.5, " but": -0.5, 'Ġ"': -2.0}),
    (["s:WTP"], {"c:SPP": 2.5, "c:PNP": -2.5}),
    # quantifiers in existential sentences, reflexive position, negative polarity "ever"
    (["BE_PL", "p:THERE"], {" a": 1.0, " many": 1.0, " some": 1.0, " no": 1.0, " several": 0.5, " few": 0.5,
                            " all": -1.5, " every": -1.5, " each": -1.5, " most": -1.5}),
    (["BE_SG", "p:THERE"], {" a": 1.0, " some": 0.8, " no": 1.0, " all": -1.5, " every": -1.5, " each": -1.5, " most": -1.5}),
    (["NEG_T", "p:NEG_STEM"], {}),
    (["THAT"], {" themselves": -2.0, " himself": -2.0, " herself": -2.0, " itself": -1.5}),
    (["CONJ"], {" themselves": -2.0, " himself": -2.0, " herself": -2.0, " itself": -1.5}),
    (["= really"], {" ever": -2.0}), (["NOT"], {" ever": 1.0}),
    (["HAVE"], {" ever": -1.0}), (["BE_SG"], {" ever": -1.0}), (["BE_PL"], {" ever": -1.0}),
    (["PL"], {" ever": -1.5}), (["SG"], {" ever": -1.5}), (["CC"], {" ever": -1.5}),
    (["=Which"], {"c:CL": 2.0, " should": -1.0, " will": -1.0, " can": -1.0, " did": -0.5, " could": -1.0}),
    (["= which"], {"c:CL": 0.8}),
    # dialogue
    (["QOPEN", "p:COMMA"], {"I": 0.5, "We": 0.3, "Can": 0.3, "Let": 0.3, "Thank": 0.3, "Look": 0.3}),
    (["=Let"], {"'s": 5.0}), (["='s", "p=Let"], {" go": 2.5, " play": 2.5, " see": 1.0}),
    (["APOS_S", "p:CC"], {"c:CL": 1.0, " mom": 1.5, " friend": 1.0, " house": 1.0}),
    (["APOS_S", "p:FC"], {"c:CL": 1.0, " mom": 1.5}),
    (["= and"], {"c:ED": 0.5, " the": 0.3, " she": 0.3, " he": 0.3}),
    (["= of", "p:CL"], {" the": 1.0}),
    (["= in", "p:CL"], {" the": 1.0}),
    # WikiText headings "= = Title = =" and numbers
    (["WT_EQ", "p:WT_EQ"], {"c:CC": 1.5, "Ġ=": -1.0}),
    (["CC", "p:WT_EQ"], {"Ġ=": 2.0, "c:CC": 0.5}), (["CL", "p:WT_EQ"], {"Ġ=": 2.0}),
    (["WT_EQ", "p:CC"], {"Ġ=": 2.0, "ĠĊ": 1.0}), (["WT_EQ", "p:CL"], {"Ġ=": 2.0, "ĠĊ": 1.0}),
    (["SPACE", "p:PREP"], {"1": 1.0, "2": 0.5}),
    (["=1", "p:SPACE"], {"9": 2.0, "8": 1.0}), (["=2", "p:SPACE"], {"0": 2.0}),
    (["DIGIT", "p:DIGIT"], {"c:DG": 0.5, "Ġ,": 0.5, "Ġ)": 0.3, " ,": 0.0}),
    # base-form verbs
    (["DET"], {"c:VB": -1.8}), (["DET_SG"], {"c:VB": -1.8}), (["DET_PL"], {"c:VB": -1.5}),
    (["HER"], {"c:VB": -1.0}), (["PREP"], {"c:VB": -1.5}), (["TO"], {"c:VB": 1.5}), (["MODAL"], {"c:VB": 1.5}),
    (["NEG_T"], {"c:VB": 1.5}), (["PRON_SG"], {"c:VB": -1.5}), (["PRON_PL"], {"c:VB": 0.5}),
    (["PRON_I"], {"c:VB": 0.8}), (["CC"], {"c:VB": -1.0}), (["BE_SG"], {"c:VB": -1.5}), (["BE_PL"], {"c:VB": -1.5}),
    (["VB"], {" the": 1.2, " a": 0.8, " it": 0.8, " to": 0.5, " up": 0.5, " out": 0.5, " him": 0.5, " her": 0.5,
              " them": 0.5, " me": 0.5, " you": 0.3, "c:VB": -1.0}),
    # irregular past tense vs participle
    (["CC"], {"c:PAST": 1.0, "c:PART": -1.5}), (["FC"], {"c:PAST": 1.0, "c:PART": -1.5}),
    (["PRON_SG"], {"c:PAST": 1.0, "c:PART": -1.5}), (["PRON_PL"], {"c:PAST": 1.0, "c:PART": -1.5}),
    (["PRON_I"], {"c:PAST": 1.0, "c:PART": -1.5}), (["PL"], {"c:PAST": 0.5, "c:PART": -1.0}),
    (["SG"], {"c:PAST": 0.5, "c:PART": -1.0}),
    (["HAVE"], {"c:PART": 2.0, "c:PAST": -2.0}), (["BE_SG"], {"c:PART": 1.5, "c:PAST": -2.0}),
    (["BE_PL"], {"c:PART": 1.5, "c:PAST": -2.0}), (["BE"], {"c:PART": 1.5, "c:PAST": -2.0}),
    (["DET"], {"c:PART": 0.3, "c:PAST": -2.0}), (["DET_SG"], {"c:PART": 0.3, "c:PAST": -2.0}),
    (["DET_PL"], {"c:PART": 0.3, "c:PAST": -2.0}), (["MODAL"], {"c:PAST": -2.0, "c:PART": -1.5}),
    (["NEG_T"], {"c:PAST": -1.5}),
    # reflexives agree with the subject
    (["ED", "p:CC"], {" himself": 1.0, " herself": 1.0, " itself": -1.5, " themselves": -1.5}),
    (["PL", "p:CC"], {" himself": 1.0, " herself": 1.0, " itself": -1.5, " themselves": -1.5}),
    (["ED", "p:PL"], {" themselves": 1.5, " himself": -1.0, " herself": -1.0, " itself": -1.0}),
    (["ED", "p:FEM"], {" herself": 2.0, " himself": -2.0}), (["ED", "p:MASC"], {" himself": 2.0, " herself": -2.0}),
    (["PL", "p:FEM"], {" herself": 2.0, " himself": -2.0}), (["PL", "p:MASC"], {" himself": 2.0, " herself": -2.0}),
    # agreement attraction: a noun inside a prepositional phrase is rarely the subject
    (["PL", "p:PREP"], {" is": 0.6, " was": 0.6, " has": 0.6, " does": 0.5, " doesn": 0.5, " isn": 0.5,
                        " wasn": 0.5, " hasn": 0.5, " are": -0.4, " were": -0.4, " don": -0.4}),
    (["THAT"], {"c:PL": -0.6}), (["CL", "p:THAT"], {"c:PL": -0.6}),
    # pronoun gender follows the most recent gendered name or pronoun
    (["END", "s:FEM"], {" She": 1.5, " He": -1.5, " Her": 0.5, " His": -0.5}),
    (["END", "s:!FEM"], {" He": 1.5, " She": -1.5, " His": 0.5, " Her": -0.5}),
    (["CONJ", "s:FEM"], {" she": 1.2, " he": -1.2, " her": 0.6, " his": -0.6}),
    (["CONJ", "s:!FEM"], {" he": 1.2, " she": -1.2, " his": 0.6, " her": -0.6}),
    (["COMMA", "s:FEM"], {" she": 1.0, " he": -1.0}), (["COMMA", "s:!FEM"], {" he": 1.0, " she": -1.0}),
    (["QCLOSE_COMMA", "s:FEM"], {" she": 0.8, " he": -0.8}), (["QCLOSE_COMMA", "s:!FEM"], {" he": 0.8, " she": -0.8}),
    (["ED", "s:FEM"], {" her": 1.0, " his": -1.0, " him": -1.0, " herself": 1.0, " himself": -1.0}),
    (["ED", "s:!FEM"], {" his": 1.0, " him": 1.0, " her": -1.0, " himself": 1.0, " herself": -1.0}),
    (["PREP", "s:FEM"], {" her": 1.0, " his": -1.0, " him": -1.0}),
    (["PREP", "s:!FEM"], {" his": 1.0, " him": 1.0, " her": -1.0}),
    (["TO", "s:FEM"], {" her": 0.8, " his": -0.8, " him": -0.8}),
    (["TO", "s:!FEM"], {" his": 0.8, " him": 0.8, " her": -0.8}),
    (["= girl"], {" named": 3.0}), (["= boy"], {" named": 3.0}), (["= dog"], {" named": 2.0}),
    (["= cat"], {" named": 2.0}), (["= bird"], {" named": 1.5}), (["= friend"], {" named": 1.5}),
    (["= felt"], {" happy": 2.5, " sad": 2.0, " very": 1.5, " so": 1.5, " good": 1.0, " scared": 1.0, " bad": 1.0}),
    (["= was", "p:PRON_SG"], {" happy": 1.0, " very": 1.0, " so": 1.0, " sad": 0.8, " a": 0.5}),
    (["PRON_SG"], {" loved": 1.5, " liked": 1.5, " looked": 1.5, " played": 1.5, " smiled": 1.5, " ran": 1.5,
                   " found": 1.2, " got": 1.2, " felt": 1.5, " saw": 1.0, " went": 1.0, " made": 1.0, " took": 1.0,
                   " came": 1.0, " thought": 1.2, " knew": 1.0, " asked": 1.0, " gave": 1.0, " opened": 0.8}),
    (["PRON_PL"], {" loved": 1.2, " played": 1.5, " ran": 1.2, " found": 1.0, " saw": 1.0, " looked": 1.0,
                   " had": 0.5, " both": 1.0, " all": 0.5, " went": 0.8, " felt": 1.0}),
    (["CC"], {" loved": 1.2, " liked": 1.0, " looked": 1.2, " played": 1.0, " smiled": 1.2, " ran": 1.0,
              " felt": 1.0, " saw": 1.0, " went": 1.0, " wanted": 1.0, " asked": 0.8, " thought": 0.8}),
    (["ED"], {" her": 0.8, " him": 0.8, " it": 0.8, " them": 0.5, " his": 0.5, " at": 0.5}),
    (["= was", "p= it"], {" a": 1.5, " so": 1.0, " very": 1.0, " time": 0.5}),
    (["s:!WTP"], {"c:SPP": -2.5, "c:PNP": 1.0}),
]
CODE_WORDS = """String System List None True False Value Add Get Set Date Data Type Object Error Exception Array
Map File Path Int Integer Boolean Double Float Long Char Void Null Class Interface Function Method Return Request
Response Config Context Service Model View Controller Component Element Node Item Index Key Result Event Action
Handler Manager Factory Builder Util Utils Helper Test Debug Log Logger Message Text Image Button Label Input Output
Stream Buffer Reader Writer Query Table Column Row Field Property Attribute Option Options Settings Parameter Param
Args Vector Matrix Thread Task Process Async Http Url Uri Json Xml Html Api Sql Id Ui Min Max Size Count Length
Width Height Format Parse Convert Update Delete Create Insert Select Remove Clear Reset Init Start Stop Run Load Save
Open Close Read Write Send Receive Connect Execute Invoke Call Apply Filter Sort Find Search Match Check Validate
Verify Assert Expect Mock Override Static Public Private Protected Final Const Enum Struct Default Abstract Import
Export Module Package Library Framework Plugin Extension Version Build Release Server Client Host Port Socket Session
Cookie Token Auth User Admin Role Account Profile Content Status Code Source Target Base Common Core Main App
Application Window Panel Dialog Form Page Layout Style Color Font Icon Menu Tab List Grid Container Wrapper Provider
Store State Props Ref Hook Effect Callback Promise Observable Subject Stream Channel Queue Stack Tree Graph Edge
Point Line Rect Shape Mesh Material Texture Shader Render Scene Camera Light Transform Position Rotation Scale
Offset Range Region Area Zone Level Layer Group Collection Set Pair Tuple Entry Record Document Schema Template
Pattern Rule Policy Strategy Command Operation Transaction Batch Job Worker Scheduler Timer Clock Instant Duration
Period Interval Calendar Locale Currency Number Decimal Bigint Byte Bytes Bit Bits Mask Flag Flags Mode Kind Category
Tag Tags Meta Info Details Summary Description Title Header Footer Body Section Block Inline Span Div Img Src Href
Http Https Www Com Org Net Io Dev Prod Env Var Val Let Def Fn Func Lambda Println Printf Sprintf Fmt Str Len Num
Obj Arr Dict Ptr Ref Mut Impl Trait Pub Mod Crate Use Self Super This Null Nil Undefined NaN Infinity""".split()

# Cache gain multipliers by current-token category: (name cache, lower-case content cache)
CACHE_CTX = {
    "SAID": (4.0, 0.0), "QCLOSE_COMMA": (2.0, 0.0), "COMMA": (1.5, 0.5), "DET": (0.3, 2.5),
    "DET_SG": (0.3, 2.0), "DET_PL": (0.3, 2.0), "HER": (0.5, 1.5), "PREP": (2.0, 1.0), "TO": (1.5, 1.5),
    "END": (1.5, 0.0), "CL": (0.3, 0.5), "CC": (0.5, 0.3), "FR": (0.3, 0.3), "QOPEN": (1.0, 0.0),
    "PRON_SG": (0.3, 1.0), "PRON_PL": (0.3, 1.0), "BE_SG": (0.5, 1.5), "BE_PL": (0.5, 1.5),
    "MODAL": (0.3, 1.5), "NEG_T": (0.5, 1.5), "CONJ": (1.5, 1.0),
    "p:QCLOSE_COMMA": (2.0, 0.0), "s:INQ": (1.5, 1.0),
}

# everyday English vocabulary (written from general knowledge), boosted against the code/multilingual-skewed BPE prior
COMMON_WORDS = """time day year way thing man woman child children people world life hand part place week case
point home school family house room friend friends mother father mom dad baby boy girl dog cat bird fish tree park
ball toy toys car book books food water sun sky rain snow garden flower flowers door window bed table chair box
bag cake cookie apple game games story name head eyes face hair heart hands feet arm voice word words night morning
city town street road country land sea river forest mountain hill field farm animal animals bear rabbit bunny duck
frog horse lion mouse king queen prince princess teacher doctor police help idea fun lot side end top
big little small good bad new old long great high young happy sad nice kind best better pretty beautiful funny
scared angry tired hungry hot cold warm soft hard fast slow red blue green yellow white black brown pink purple
loud quiet sweet strong brave smart careful special favorite different same own sure real full empty wet dark bright
go went gone going come came coming see saw seen look looked looking play played playing run ran running walk walked
jump jumped eat ate eating make made making take took get got give gave find found found think thought know knew
want wanted like liked love loved feel felt tell told say said ask asked try tried help helped call called
open opened close closed start started stop stopped turn turned keep kept hold held bring brought put sit sat stand
stood live lived learn learned share shared smile smiled laugh laughed cry cried hug hugged climb climbed fly flew
swim swam sing sang dance danced draw drew read write wrote hear heard listen listened watch watched wait waited
need needed hope hoped decide decided remember remembered forget forgot clean cleaned build built fix fixed
again away back down here there now then today always never sometimes soon very really too also just only even
still all every each many much more most some other another together around inside outside under over after before
first last next one two three four five six seven eight nine ten hundred thousand
became became began begun later however although during within since early following several including known
called based war history state government city army series film album song music game season team player club
church university company son daughter wife husband brother sister king leader president member group number area
system public national international american british english french german united north south east west new
first second third century world year years time""".split()




def tokform(key):
    return "Ġ" + key[1:] if key.startswith(" ") else key


def silu_inv(y):
    # inverse of silu on y >= 0 (monotone branch x >= -1.28)
    lo, hi = -1.2784645, 60.0
    if y <= 0:
        return -12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if mid / (1 + math.exp(-mid)) < y:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def build(inputs, hp_over=None):
    hp = json.loads(json.dumps(HP))
    hp.update(hp_over or {})
    inputs = Path(inputs)
    arch = json.loads((inputs / "architecture.json").read_text())
    tok = json.loads((inputs / "tokenizer.json").read_text())
    cfg = arch["config"]
    V = cfg["vocab_size"]
    toks = token_table(tok, V)
    vocab = tok["model"]["vocab"]
    eos = cfg["eos_token_id"]
    lp, PF = unigram_prior(tok, toks, V, hp)

    def tid(form):
        return vocab.get(form)

    # ---------------- lexical categories ----------------
    cat_tokens = {c: set() for c in list(CATS) + list(TOKEN_CATS)}
    fw_word = set()
    for c, words in CATS.items():
        for w in words.split():
            forms = ["Ġ" + w, "Ġ" + w.capitalize()]
            if w == "i":
                forms = ["ĠI", "I"]
            if w.capitalize() in NOSPACE_STARTS:
                forms.append(w.capitalize())
            for f in forms:
                if f in vocab:
                    cat_tokens[c].add(vocab[f])
                    fw_word.add(vocab[f])
    for c, forms in TOKEN_CATS.items():
        for f in forms:
            if f in vocab:
                cat_tokens[c].add(vocab[f])
    for w in NOSPACE_STARTS:
        if w in vocab and re.fullmatch(r"[A-Za-z]+", w):
            fw_word.add(vocab[w])
    fw_punct = {vocab[p] for p in PUNCT if p in vocab}
    is_fw = np.zeros(V, bool)
    is_fw[list(fw_word | fw_punct)] = True

    def arr(fn):
        return np.array([bool(fn(i, t)) for i, t in enumerate(toks)])

    alpha_sp = arr(lambda i, t: re.fullmatch(r"Ġ[A-Za-z]+", t))
    alpha_ns = arr(lambda i, t: re.fullmatch(r"[A-Za-z]+", t))
    PXm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{1,3}", t) and t[1:] not in SHORT_WORDS) & ~is_fw
    CPXm = arr(lambda i, t: re.fullmatch(r"Ġ[A-Z][a-z]{0,2}", t) and t[1:].lower() not in SHORT_WORDS) & ~is_fw
    CLm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]+", t)) & ~is_fw & ~PXm
    CCm = arr(lambda i, t: re.fullmatch(r"Ġ[A-Z][a-z]+", t)) & ~is_fw & ~CPXm
    irr = {vocab["Ġ" + w] for w in IRREGULAR_PLURALS if "Ġ" + w in vocab}
    PLm = (arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}[^s]s", t)) | arr(lambda i, t: i in irr)) & CLm
    EDm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ed", t)) & CLm
    INGm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ing", t)) & CLm
    LYm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ly", t)) & CLm
    SGm = CLm & ~PLm & ~EDm & ~INGm & ~LYm
    FRm = arr(lambda i, t: re.fullmatch(r"[a-z]+", t)) & ~is_fw
    FCm = arr(lambda i, t: re.fullmatch(r"[A-Z][a-z]+", t)) & ~is_fw
    DGm = arr(lambda i, t: re.fullmatch(r"Ġ?[0-9]+", t))
    PUm = arr(lambda i, t: re.fullmatch(r"Ġ?[!-/:-@\[-`{-~]+", t)) & ~is_fw
    WSm = arr(lambda i, t: re.fullmatch(r"[ĠĊĉ]+", t))
    NAm = arr(lambda i, t: (not t.isascii()) and re.fullmatch(r"[ĠĊĉ]+", t) is None) & ~is_fw
    past_set = {vocab["Ġ" + w] for w in PAST_IRR if "Ġ" + w in vocab}
    part_set = {vocab["Ġ" + w] for w in PART_IRR if "Ġ" + w in vocab}
    PASTm = arr(lambda i, t: i in past_set)
    vb_set = {vocab["Ġ" + w] for w in BASE_VERBS if "Ġ" + w in vocab}
    VBm = arr(lambda i, t: i in vb_set)
    PARTm = arr(lambda i, t: i in part_set)
    SPPm = arr(lambda i, t: t in ("Ġ,", "Ġ.", "Ġ;", "Ġ:", "Ġ)", "Ġ!", "Ġ?", "Ġ'", "Ġ@"))
    PNPm = arr(lambda i, t: t in (",", ".", ";", ":", ")", "!", "?", '."', ',"', '!"', '?"', "'s", "'t", "'", "'m", "'re", "'ll", "'d", "'ve"))
    out_cls = {"VB": VBm, "PAST": PASTm, "PART": PARTm, "SPP": SPPm, "PNP": PNPm, "CL": CLm, "CC": CCm, "PL": PLm, "SG": SGm, "ED": EDm, "ING": INGm, "LY": LYm, "FR": FRm,
               "FC": FCm, "NS": alpha_ns, "SP": alpha_sp, "DG": DGm, "PU": PUm, "WS": WSm, "NA": NAm,
               "FWW": arr(lambda i, t: i in fw_word), "FWP": arr(lambda i, t: i in fw_punct), "PX": PXm, "CPX": CPXm}
    NC = len(out_cls)
    cls_names = list(out_cls)

    # input categories
    feat_in = {}
    for c, s in cat_tokens.items():
        a = np.zeros(V, bool)
        a[list(s)] = True
        feat_in[c] = a
    for c in ("CL", "CC", "PL", "SG", "ED", "ING", "LY", "FR", "FC", "PX", "CPX", "VB"):
        feat_in[c] = out_cls[c]
    feat_in["DIGIT"] = DGm
    fem = {vocab[f] for w in FEMALE_NAMES for f in ("Ġ" + w, w) if f in vocab}
    masc = {vocab[f] for w in MALE_NAMES for f in ("Ġ" + w, w) if f in vocab}
    feat_in["FEM"] = arr(lambda i, t: i in fem)
    feat_in["MASC"] = arr(lambda i, t: i in masc)
    bos = np.zeros(V, bool)
    bos[eos] = True
    feat_in["BOS"] = bos
    rank = np.empty(V, dtype=np.int64)
    rank[np.argsort(-lp, kind="stable")] = np.arange(V)
    content = (CLm | CCm | FRm | FCm | PXm | CPXm) & (rank >= hp["content_rank"])
    feat_in["content"] = content
    feat_in["name"] = (CCm | FCm | CPXm) & (rank >= hp["content_rank"])
    feat_in["lower"] = (CLm | FRm | PXm) & (rank >= hp["content_rank"])
    in_names = list(feat_in)
    NI = len(in_names)
    prev_used = {"content", "name", "lower"}
    for conds, _ in RULES:
        prev_used |= {c[2:] for c in conds if c.startswith("p:")}
    prev_used |= {c[2:] for c in CACHE_CTX if c.startswith("p:")}
    prev_names = [n for n in in_names if n in prev_used]
    NPI = len(prev_names)

    # function-token output one-hots: every rule target plus punctuation and sentence starters
    targets = []
    for conds, boosts in RULES:
        for k in boosts:
            if not k.startswith("c:"):
                targets.append(tokform(k))
    targets += PUNCT + NOSPACE_STARTS
    for c in ("PRON_SG", "PRON_PL", "BE_SG", "BE_PL", "HAVE", "MODAL", "DET", "DET_SG", "DET_PL", "PREP", "CONJ", "NEG_STEM"):
        targets += ["Ġ" + w for w in CATS[c].split()]
    fw_tokens = []
    for f in targets:
        if f in vocab and vocab[f] not in fw_tokens:
            fw_tokens.append(vocab[f])
    fw_tokens = fw_tokens[: hp["max_fwo"]]
    fw_index = {t: k for k, t in enumerate(fw_tokens)}
    NFW = len(fw_tokens)

    L = Layout()
    ONE = L.alloc("one", 1).start
    PRIOR = L.alloc("prior", 1).start
    CLS = L.alloc("cls", NC)
    FWO = L.alloc("fwo", NFW)
    DC = hp["code_dim"]
    CO1 = L.alloc("co1", DC)
    CO2 = L.alloc("co2", DC)
    FI = L.alloc("feat_in", NI)
    DP = hp["prev_dim"]
    PREV = L.alloc("prev", DP)
    PFE = L.alloc("pfeat", NPI)
    INQ = L.alloc("inq", 1).start
    PST = L.alloc("pstyle", 1).start
    GEN = L.alloc("gender", 1).start
    out_dims = list(range(PRIOR, CO1.stop))

    keys = {}
    key_of = np.empty(V, dtype=np.int64)
    for i, t in enumerate(toks):
        k = t.removeprefix("Ġ")
        if re.fullmatch(r"[A-Za-z]+", k):
            k = k.lower()
        else:
            k = t
        key_of[i] = keys.setdefault(k, len(keys))
    codes = rand_codes(len(keys), DC, 1234)[key_of]
    codes[eos] = 0.0
    fw_codes = codes[fw_tokens]

    # ---------------- embedding ----------------
    E = torch.zeros((V, D), dtype=torch.float32)
    E[:, ONE] = 1.0
    E[:, PRIOR] = torch.from_numpy(S_O * lp).float()
    for k, c in enumerate(cls_names):
        E[:, CLS.start + k] = torch.from_numpy(S_O * out_cls[c].astype(np.float32))
    E[fw_tokens, FWO] = torch.eye(NFW) * S_O
    # a cache hit matters more for a rare word: scale its copy code by its prior surprisal
    rarity = np.clip(1.0 + hp["copy_kappa"] * (-lp - 10.0) / 4.0, 0.3, 3.0)
    copyw = torch.from_numpy((content * rarity).astype(np.float32))
    E[:, CO1] = torch.from_numpy(codes) * (S_O * copyw[:, None])
    E[:, CO2] = torch.from_numpy(codes) * S_I
    for k, n in enumerate(in_names):
        E[:, FI.start + k] = torch.from_numpy(S_F * feat_in[n].astype(np.float32))

    W = {name: torch.zeros(shape, dtype=torch.float32) for name, shape in arch["tensors"].items() if name != "lm_head.weight"}
    W["model.embed_tokens.weight"] = E

    def xs(dim_scale):
        return 1.0 / (SQ * dim_scale)

    fin = torch.full((D,), -1.0)
    G = 1.0 / (SQ * S_O * U)
    fin[out_dims] = G - 1.0
    W["model.norm.weight"] = fin

    mlp_used = {}

    def mlp_unit(layer, gate, up, down):
        i = mlp_used.get(layer, 0)
        mlp_used[layer] = i + 1
        p = f"model.layers.{layer}.mlp."
        W[p + "gate_proj.weight"][i] = gate
        W[p + "up_proj.weight"][i] = up
        W[p + "down_proj.weight"][:, i] = down

    G0 = 8.0
    SG0 = G0 / (1 + math.exp(-G0))
    grid = np.linspace(-8, 8, 16001)
    dens = np.exp(-grid ** 2 / 2) / math.sqrt(2 * math.pi)
    silu = grid / (1 + np.exp(-grid))
    KPM = math.sqrt(0.5 * float(np.sum(silu ** 2 * dens) * (grid[1] - grid[0]) * 2))
    PREV_E = 0.05 / math.sqrt(DP)
    code_read = xs(S_I / math.sqrt(DC))

    # ---------------- layer 0 MLP: prior channel + grammar rules ----------------
    one = torch.zeros(D)
    one[ONE] = 1.0 / SQ
    g = torch.zeros(D)
    g[ONE] = G0 / SQ
    d = torch.zeros(D)
    d[PRIOR] = U * hp["temp"] / SG0
    mlp_unit(0, g, one, d)

    ALPHA = 16.0
    SA = (ALPHA * 0.5) / (1 + math.exp(-ALPHA * 0.5))
    gsc = hp["grammar"]

    def cond_vec(c):
        v = torch.zeros(D)
        if c.startswith("p="):
            t = vocab[tokform(c[2:])]
            cc = torch.from_numpy(codes[t, :DP] * 16.0)
            v[PREV] = cc / (SQ * PREV_E * float(cc @ cc) / math.sqrt(1.0))
        elif c.startswith("="):
            t = vocab[tokform(c[1:])]
            v[CO2] = torch.from_numpy(codes[t]) / (SQ * S_I)
        elif c.startswith("p:"):
            v[PFE.start + prev_names.index(c[2:])] = xs(S_F)
        elif c.startswith("s:"):
            name = c[2:]
            neg = name.startswith("!")
            v[{"INQ": INQ, "WTP": PST, "FEM": GEN}[name.lstrip("!")]] = (-1.0 if neg else 1.0) * xs(S_F)
        else:
            v[FI.start + in_names.index(c)] = xs(S_F)
        return v

    for conds, boosts in RULES:
        if not boosts:
            continue
        missing = [c for c in conds if c.lstrip("p").startswith("=") and tokform(c.lstrip("p")[1:]) not in vocab]
        if missing:
            continue
        gate = torch.zeros(D)
        for c in conds:
            gate += ALPHA * cond_vec(c)
        gate[ONE] -= ALPHA * (len(conds) - 0.5) / SQ
        down = torch.zeros(D)
        scale = gsc * hp["rule_scale"].get(conds[0], 1.0)
        for k, b in boosts.items():
            if k.startswith("c:"):
                down[CLS.start + cls_names.index(k[2:])] += U * b * scale / SA
            else:
                t = vocab.get(tokform(k))
                if t is not None and t in fw_index:
                    down[FWO.start + fw_index[t]] += U * b * scale / SA
        layer = 1 if any(c.startswith("s:") for c in conds) else 0
        mlp_unit(layer, gate, one, down)

    # ---------------- linear attention helpers ----------------
    def lin(layer):
        return f"model.layers.{layer}.linear_attn."

    def lin_head(layer, h, decay):
        p = lin(layer)
        W[p + "norm.weight"][:] = 1.0
        for base in (0, 2048):
            W[p + "in_proj_qkv.weight"][base + h * 128, ONE] = 4.0 / SQ
            W[p + "conv1d.weight"][base + h * 128, 0, 3] = 1.0
        if decay == "full":
            W[p + "A_log"][h] = 10.0
            W[p + "dt_bias"][h] = 10.0
        else:
            W[p + "A_log"][h] = -30.0
            W[p + "dt_bias"][h] = 0.0
        W[p + "in_proj_b.weight"][h, ONE] = 20.0 / SQ
        W[p + "in_proj_z.weight"][h * 128:(h + 1) * 128, ONE] = G0 / SQ

    VB = 4096
    # ---------------- layer 0 attention: previous-token code and categories ----------------
    p0 = lin(0)
    lin_head(0, 0, "full")
    lin_head(0, 1, "full")
    for i in range(DP):
        for sgn, ch in ((1.0, i), (-1.0, 64 + i)):
            W[p0 + "in_proj_qkv.weight"][VB + ch, CO2.start + i] = sgn * code_read
            W[p0 + "conv1d.weight"][VB + ch, 0, 2] = 1.0
        W[p0 + "out_proj.weight"][PREV.start + i, i] = PREV_E * KPM / SG0
        W[p0 + "out_proj.weight"][PREV.start + i, 64 + i] = -PREV_E * KPM / SG0
    assert NPI <= 126
    for k, n in enumerate(prev_names):
        ch = 128 + k
        W[p0 + "in_proj_qkv.weight"][VB + ch, FI.start + in_names.index(n)] = 8.0 * xs(S_F)
        W[p0 + "conv1d.weight"][VB + ch, 0, 2] = 1.0
        W[p0 + "out_proj.weight"][PFE.start + k, ch] = S_F / (8.0 / (64.0 / math.sqrt(128.0)) * SG0)
    W[p0 + "in_proj_qkv.weight"][VB + 255, ONE] = 64.0 / SQ
    W[p0 + "conv1d.weight"][VB + 255, 0, 2] = 1.0

    # ---------------- layer 1 attention: function-token style cache + inside-quote state ----------------
    p1 = lin(1)
    if hp["style_on"]:
        A_ = 16.0
        per = 127
        nh = (NFW + per - 1) // per
        assert nh <= 3
        lr = math.log(hp["style_rate"] / (1 - hp["style_rate"]))
        for h in range(nh):
            lin_head(1, h, "none")
            W[p1 + "in_proj_b.weight"][h, ONE] = lr / SQ
            for j in range(per):
                k = h * per + j
                if k >= NFW:
                    break
                row = VB + h * 128 + j
                W[p1 + "in_proj_qkv.weight"][row, CO2] = torch.from_numpy(fw_codes[k]) * (A_ / (SQ * S_I))
                W[p1 + "in_proj_qkv.weight"][row, ONE] = -A_ * 0.5 / SQ
                W[p1 + "conv1d.weight"][row, 0, 2] = 1.0
                rms1 = math.sqrt(2 * (A_ * 0.5) ** 2 / 128.0)
                W[p1 + "out_proj.weight"][FWO.start + k, h * 128 + j] = hp["style_gain"] * U * rms1 / (A_ * 0.5) / SG0
            row = VB + h * 128 + 127
            W[p1 + "in_proj_qkv.weight"][row, ONE] = A_ * 0.5 / SQ
            W[p1 + "conv1d.weight"][row, 0, 2] = 1.0
    hq = 3
    lin_head(1, hq, "none")
    qf = [in_names.index(c) for c in ("QOPEN", "QCLOSE", "QCLOSE_COMMA")]
    W[p1 + "in_proj_b.weight"][hq, ONE] = -14.0 / SQ
    for k in qf:
        W[p1 + "in_proj_b.weight"][hq, FI.start + k] = 28.0 * xs(S_F)
    for sgn, ch in ((1.0, 0), (-1.0, 64)):
        row = VB + hq * 128 + ch
        W[p1 + "in_proj_qkv.weight"][row, FI.start + qf[0]] = sgn * 8.0 * xs(S_F)
        W[p1 + "in_proj_qkv.weight"][row, FI.start + qf[1]] = -sgn * 8.0 * xs(S_F)
        W[p1 + "in_proj_qkv.weight"][row, FI.start + qf[2]] = -sgn * 8.0 * xs(S_F)
        W[p1 + "conv1d.weight"][row, 0, 3] = 1.0
    W[p1 + "out_proj.weight"][INQ, hq * 128] = S_F / (math.sqrt(128.0) * SG0)
    W[p1 + "out_proj.weight"][INQ, hq * 128 + 64] = -S_F / (math.sqrt(128.0) * SG0)
    # head 4: punctuation style (+1 after spaced punctuation " ,", -1 after attached ",")
    hs = 4
    lin_head(1, hs, "none")
    W[p1 + "in_proj_b.weight"][hs, ONE] = -14.0 / SQ
    for cat, sg in (("SPPT", 1.0), ("PNPT", -1.0)):
        k = FI.start + in_names.index(cat)
        W[p1 + "in_proj_b.weight"][hs, k] = 28.0 * xs(S_F)
        for sgn, ch in ((1.0, 0), (-1.0, 64)):
            W[p1 + "in_proj_qkv.weight"][VB + hs * 128 + ch, k] = sgn * sg * 8.0 * xs(S_F)
    for ch in (0, 64):
        W[p1 + "conv1d.weight"][VB + hs * 128 + ch, 0, 3] = 1.0
    W[p1 + "out_proj.weight"][PST, hs * 128] = S_F / (math.sqrt(128.0) * SG0)
    W[p1 + "out_proj.weight"][PST, hs * 128 + 64] = -S_F / (math.sqrt(128.0) * SG0)
    # head 5: gender of the most recent name / personal pronoun (+1 female, -1 male)
    hg = 5
    lin_head(1, hg, "none")
    W[p1 + "in_proj_b.weight"][hg, ONE] = -14.0 / SQ
    for cat, sg in (("FEM", 1.0), ("FEMP", 1.0), ("MASC", -1.0), ("MASCP", -1.0)):
        k = FI.start + in_names.index(cat)
        W[p1 + "in_proj_b.weight"][hg, k] = 28.0 * xs(S_F)
        for sgn, ch in ((1.0, 0), (-1.0, 64)):
            W[p1 + "in_proj_qkv.weight"][VB + hg * 128 + ch, k] = sgn * sg * 8.0 * xs(S_F)
    for ch in (0, 64):
        W[p1 + "conv1d.weight"][VB + hg * 128 + ch, 0, 3] = 1.0
    W[p1 + "out_proj.weight"][GEN, hg * 128] = S_F / (math.sqrt(128.0) * SG0)
    W[p1 + "out_proj.weight"][GEN, hg * 128 + 64] = -S_F / (math.sqrt(128.0) * SG0)

    # ---------------- layer 2 attention: context-gated content caches ----------------
    if hp["cache_on"]:
        p1 = lin(2)
        heads_per = DC // 64
        caches = hp["caches"]  # list of (kind, rate, gain)
        for ci_, (kind, rate, gain) in enumerate(caches):
            feat = in_names.index({"name": "name", "lower": "lower", "all": "content"}[kind])
            cctx = dict(CACHE_CTX)
            cctx.update({k: tuple(v) for k, v in hp["cache_ctx_over"].items()})
            ctx = {c: v[0 if kind == "name" else 1] for c, v in cctx.items()} if kind != "all" else {}
            z0 = silu_inv(gain)
            for s in range(heads_per):
                h = ci_ * heads_per + s
                lin_head(2, h, "none")
                logit_rate = math.log(rate / (1 - rate))
                W[p1 + "in_proj_b.weight"][h, ONE] = -14.0 / SQ
                W[p1 + "in_proj_b.weight"][h, PFE.start + prev_names.index(in_names[feat])] = (14.0 + logit_rate) * xs(S_F)
                for i in range(64):
                    for sgn, ch in ((1.0, i), (-1.0, 64 + i)):
                        row = VB + h * 128 + ch
                        W[p1 + "in_proj_qkv.weight"][row, CO2.start + s * 64 + i] = sgn * code_read
                        W[p1 + "conv1d.weight"][row, 0, 2] = 1.0
                zrow = W[p1 + "in_proj_z.weight"][h * 128:(h + 1) * 128]
                zrow[:, ONE] = z0 / SQ
                for c, mult in ctx.items():
                    zc = silu_inv(gain * mult * hp["ctx_scale"]) - z0
                    zrow += zc * cond_vec(c)
                amp = U * KPM / math.sqrt(DC)
                for i in range(64):
                    W[p1 + "out_proj.weight"][CO1.start + s * 64 + i, h * 128 + i] = amp
                    W[p1 + "out_proj.weight"][CO1.start + s * 64 + i, h * 128 + 64 + i] = -amp

    # ---------------- layer 3 attention: induction head ----------------
    if hp["ind_on"]:
        pa = "model.layers.3.self_attn."
        hdim = 256
        for i in range(DP):
            W[pa + "q_proj.weight"][64 + i, CO2.start + i] = code_read
            W[pa + "k_proj.weight"][64 + i, PREV.start + i] = 1.0 / (SQ * PREV_E)
        sink = 64 + DP
        W[pa + "q_proj.weight"][sink, ONE] = math.sqrt(DP) / SQ * hp["ind_sink"]
        W[pa + "k_proj.weight"][sink, FI.start + in_names.index("BOS")] = xs(S_F) * math.sqrt(DP)
        W[pa + "q_proj.weight"][hdim:2 * hdim, ONE] = 10.0 / SQ
        W[pa + "q_norm.weight"][:] = hp["ind_qk"] - 1.0
        W[pa + "k_norm.weight"][:] = hp["ind_qk"] - 1.0
        for i in range(DC):
            W[pa + "v_proj.weight"][i, CO2.start + i] = xs(S_I)
        W[pa + "o_proj.weight"][CO1, 0:DC] = torch.eye(DC) * (hp["ind_gain"] * U)
        W[pa + "o_proj.weight"][FWO, 0:DC] = torch.from_numpy(fw_codes) * (hp["ind_fw"] * U)

    out = {k: v.to(torch.bfloat16) for k, v in W.items()}
    out["lm_head.weight"] = out["model.embed_tokens.weight"]
    build.info = {"NFW": NFW, "NI": NI, "NC": NC, "dims": L.n, "mlp0": mlp_used.get(0)}
    return out


if __name__ == "__main__":
    from safetensors.torch import save_file

    tensors = build("/app/inputs")
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()
    save_file(tensors, "/app/submission/model.safetensors")
