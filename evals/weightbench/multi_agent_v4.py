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


SMART_PUNCT_TOKENS = {"âĢľ", "âĢĿ", ".âĢĿ", ",âĢĿ", "!âĢĿ", "?âĢĿ", "ĠâĢľ", "âĢĻs", "âĢĻt", "âĢĻ", "âĢĶ", "âĢĵ"}
PLAIN_WS_TOKENS = {"Ġ", "Ċ", "ĊĊ", "ĠĊ", "ĊĊĊ"}
CODE_SYM_CHARS = set("_/\\<>{}[]|#$%^*~`")


def _is_ascii_bpe(t):
    return all(c.isascii() or c in "ĠĊĉ" for c in t)


def prior_features(toks, out_deg=None, fix_prior=False):
    pats = {
        "sp_lower": r"Ġ[a-z]+", "sp_cap": r"Ġ[A-Z][a-z]+", "frag_lower": r"[a-z]+",
        "frag_cap": r"[A-Z][a-z]+", "allcaps": r"Ġ?[A-Z]{2,}", "punct": r"[!-/:-@\[-`{-~]{1,2}",
        "sp_punct": r"Ġ[!-/:-@\[-`{-~]{1,2}", "digit": r"Ġ?[0-9]+",
    }
    F = {k: np.array([1.0 if re.fullmatch(p, t) else 0.0 for t in toks]) for k, p in pats.items()}
    if not fix_prior:
        F["ws"] = np.array([1.0 if re.fullmatch(r"[ĠĊĉ]+", t) else 0.0 for t in toks])
        F["nonascii"] = np.array([1.0 if (not t.isascii()) and re.fullmatch(r"[ĠĊĉ]+", t) is None else 0.0 for t in toks])
        F["mixed"] = np.array([1.0 if t.isascii() and re.search(r"[a-zA-Z]", t) and re.fullmatch(r"Ġ?[a-zA-Z]+", t) is None else 0.0 for t in toks])
        F["ws_indent"] = np.zeros(len(toks), dtype=np.float64)
        F["code_sym"] = np.zeros(len(toks), dtype=np.float64)
        F["px_scaff"] = np.zeros(len(toks), dtype=np.float64)
    else:
        F["ws"] = np.array([1.0 if t in PLAIN_WS_TOKENS else 0.0 for t in toks])
        F["ws_indent"] = np.array([1.0 if (re.fullmatch(r"[ĠĊĉ]+", t) is not None and t not in PLAIN_WS_TOKENS) else 0.0 for t in toks])
        F["nonascii"] = np.array([1.0 if (not _is_ascii_bpe(t)) and (t not in SMART_PUNCT_TOKENS) else 0.0 for t in toks])
        F["mixed"] = np.array([1.0 if _is_ascii_bpe(t) and re.search(r"[a-zA-Z]", t) and re.fullmatch(r"Ġ?[a-zA-Z]+", t) is None else 0.0 for t in toks])
        F["code_sym"] = np.array([1.0 if _is_ascii_bpe(t) and any(c in CODE_SYM_CHARS for c in t) and not (t.startswith("<") and t.endswith(">")) else 0.0 for t in toks])
        if out_deg is not None:
            F["px_scaff"] = np.array([1.0 if (re.fullmatch(r"Ġ[A-Za-z]{1,2}", t) is not None and t[1:].lower() not in SHORT_WORDS and out_deg[i] >= 15) else 0.0 for i, t in enumerate(toks)])
        else:
            F["px_scaff"] = np.zeros(len(toks), dtype=np.float64)
    F["special"] = np.array([1.0 if t.startswith("<") and t.endswith(">") and len(t) > 2 else 0.0 for t in toks])
    F["len"] = np.array([min(len(t.removeprefix("Ġ")), 12) for t in toks], dtype=np.float64)
    return F

# Scalar gains tuned externally on the disjoint dev split (no data is read at build time).
HP.update(json.loads('{"ind_gain": 8.4, "caches": [["name", 0.1, 2.8], ["lower", 0.3, 1.5], ["lower", 0.05, 1.5], ["all", 0.5, 0.5]], "rule_scale": {"CL": 1.4, "CC": 1.4, "BE_SG": 0.7, "SAID": 0.7}}'))

# Multi-agent v4 extensions (all independently ablatable; 0 = exact Opus 5.5 behavior)
HP.update({
    # Agent 2: LM, Grammar & BLiMP Specialist
    "prior_fix_on": 0,
    "pr_w_fixed": {
        "sp_lower": 3.000, "sp_cap": 2.667, "frag_lower": -0.833, "frag_cap": 1.167,
        "allcaps": -1.167, "punct": 0.667, "sp_punct": 2.500, "digit": 4.0, "ws": 0.167,
        "ws_indent": -3.5, "nonascii": -4.5, "mixed": -0.8, "code_sym": -3.0, "px_scaff": -2.2,
        "special": -4.0, "len": -0.167,
    },
    "lex_fix_on": 0,
    "l45_state_on": 0,
    "self_rep_pen": 0.0,
    "subj_num_gain": 1.5,
    "pp_override_gain": 1.8,
    "anaphor_gain": 1.5,
    "npi_gain": 1.5,
    "aux_part_gain": 1.4,
    "there_gain": 1.4,
    "dom_gain": 0.9,
    "dom_rate": 0.35,
    "bigram_gain": 1.0,
    "blimp_gain": 1.2,
    "a_an_gain": 2.6,
    # Agent 1: LAMBADA & Copying Specialist
    "co1_rank": 300,
    "rare_rank": 1800,
    "ind_recency": 0.0,
    "ind_stop_damp": 0.0,
    "ind2_on": 0, "ind2_gain": 6.0, "ind2_fw": 2.5, "ind2_qk": 3.0, "ind2_sink": 0.58,
    "skip_ind_gain": 2.5, "skip_ind_fw": 0.8, "skip_ind_sink": 0.58,
    "ent_on": 0, "ent_gain": 12.0, "ent_recent_gain": 5.0, "ent_temp": 20.0, "ent_sink": 0.65, "ent_gate_bias": -2.6,
    "cnt_gain": 4.0, "cnt_recent_gain": 2.5, "cnt_sink": 0.62, "cnt_gate_bias": -2.2,
    "rare_on": 0, "rare_gain": 6.0, "rare_temp": 22.0, "rare_sink": 0.62, "rare_gate_bias": -2.4,
    "cls_ind_gain": 4.0, "cls_ind_sink": 0.95, "cls_ind_gate_bias": -2.2,
})

# Specialist 2 zero-training linguistic lexicons & rules
VOWEL_EXC_CONS = set("""use used user users useful useless usual usually unit united union unique
universal university universe uniform europe european euro one once uk usa utah utility""".split())
VOWEL_EXC_VOWEL = set("""hour hours hourly honest honestly honesty honor honour honorable heir herb herbal""".split())
IRREGULAR_PLURALS_EXTRA = """knives leaves lives loaves shelves thieves wives wolves halves calves elves scarves
analyses bases crises diagnoses hypotheses oases theses criteria phenomena matrices indices vertices
radii nuclei stimuli foci gentlemen policemen firemen businessmen chairmen spokesmen fishermen freshmen
octopi data media""".split()
PL_SUFFIX_EXC = ("ss", "us", "is", "ous", "ics")
PL_WORD_EXC = set("""news series species lens gas plus bus thus chaos yes always perhaps besides sometimes
towards afterwards upstairs downstairs outdoors indoors politics physics mathematics economics athletics
gymnastics linguistics statistics acoustics ethics tactics graphics comics clothes""".split())
PAST_IRR_EXTRA = """forbade forgave mistook overtook undertook withdrew sprang stank shrank swore""".split()
PART_IRR_EXTRA = """forbidden forgiven mistaken overtaken undertaken withdrawn sprung stunk shrunk sworn
beaten proven woven swollen borne born been""".split()
FEMALE_NOUNS_SG = """woman girl mother mom mommy mama sister daughter wife aunt queen princess grandmother
grandma lady actress waitress girlfriend niece bride maid witch fairy duchess empress hostess heiress heroine""".split()
MALE_NOUNS_SG = """man boy father dad daddy brother son husband uncle king prince grandfather grandpa guy
gentleman actor waiter boyfriend nephew policeman fireman businessman chairman spokesman fisherman wizard
knight lord duke host heir hero""".split()
BASE_VERBS_EXTRA = """talk turn admire annoy attack avoid boycott criticize defend describe destroy discuss
disturb embarrass examine frighten hate hire ignore impress injure inspect notice observe praise protect
question respect scare shock study support surprise trust warn worry hurt sell teach shoot burn
arrive die appear disappear occur exist collapse vanish emerge blush cough sneeze yawn faint
break choose drive freeze rise shake steal swear wear draw blow tear bite beat shrink sleep wake
bake paint push drop pick touch kiss discover prefer refuse promise plan agree expect own""".split()
VERB_3SG_LIST = """says goes gets makes knows thinks takes sees comes wants looks uses finds gives tells
works calls tries asks needs feels becomes leaves puts means keeps lets begins seems helps talks turns
starts shows hears plays runs moves likes lives believes holds brings happens writes provides sits stands
loses pays meets includes continues sets learns changes leads understands watches follows stops creates
speaks reads allows adds spends grows opens walks wins offers remembers loves considers appears buys waits
serves dies sends expects builds stays falls cuts reaches kills remains eats drinks breaks chooses drives
forgets freezes hides rides rises shakes steals swears throws wears draws flies blows tears bites beats
sings swims rings sinks shrinks sleeps wakes smiles laughs cries jumps climbs dances shares cleans washes
cooks bakes fixes paints catches pushes pulls carries drops picks touches kisses hugs visits explores
discovers admires annoys attacks avoids boycotts criticizes defends describes destroys discusses disturbs
embarrasses examines frightens hates hires ignores impresses injures inspects notices observes praises
protects questions respects scares shocks studies supports surprises trusts warns worries hurts sells
teaches shoots burns arrives disappears occurs exists collapses vanishes emerges blushes coughs sneezes
yawns faints prefers refuses promises plans agrees owns""".split()
ADJECTIVES_LIST = """good new first last long great little own other old right big high different small large
next early young important public bad same able happy sad angry excited scared tired hungry thirsty sick
healthy strong weak fast slow tall short wide narrow deep shallow heavy light hard soft smooth rough clean
dirty wet dry hot cold warm cool bright dark loud quiet sweet sour red blue green yellow orange purple pink
brown black white gray grey golden silver shiny pretty beautiful ugly nice kind mean funny silly smart clever
brave shy proud surprised curious special magical tiny huge giant round square sharp broken open closed empty
full busy free safe dangerous easy difficult simple complex true false real fake rich poor famous popular
common rare strange weird normal usual modern ancient local national international american british french
german english wooden plastic metal stone fresh stale ripe rotten expensive cheap boring interesting amazing
wonderful terrible horrible awful lovely cute fluffy furry gentle wild tough pleasant impossible likely
certain sure bound ready""".split()
INTRANSITIVE_VERBS = """arrive arrives arrived arriving die dies died dying sleep sleeps slept sleeping
laugh laughs laughed laughing smile smiles smiled smiling cry cries cried crying appear appears appeared
disappear disappears disappeared happen happens happened occur occurs occurred exist exists existed
wait waits waited stay stays stayed remain remains remained vanish vanishes vanished emerge emerges emerged
collapse collapses collapsed faint faints fainted blush blushes blushed cough coughs coughed
sneeze sneezes sneezed yawn yawns yawned fall falls fell fallen go goes went gone come comes came
sit sits sat stand stands stood rise rises rose risen listen listens listened""".split()
TRANSITIVE_VERBS = """admire admires admired annoy annoys annoyed attack attacks attacked avoid avoids avoided
boycott boycotts boycotted bring brings brought buy buys bought carry carries carried catch catches caught
cause causes caused choose chooses chose clean cleans cleaned create creates created criticize criticizes
criticized defend defends defended describe describes described destroy destroys destroyed discuss discusses
discussed disturb disturbs disturbed embarrass embarrasses embarrassed examine examines examined
expect expects expected find finds found fix fixes fixed frighten frightens frightened give gives gave
hate hates hated hire hires hired hold holds held hug hugs hugged ignore ignores ignored impress impresses
impressed include includes included injure injures injured inspect inspects inspected keep keeps kept
kill kills killed kiss kisses kissed like likes liked love loves loved make makes made meet meets met
need needs needed notice notices noticed observe observes observed own owns owned praise praises praised
prefer prefers preferred protect protects protected put puts question questions questioned raise raises raised
reach reaches reached remember remembers remembered respect respects respected scare scares scared
send sends sent shock shocks shocked show shows showed support supports supported surprise surprises surprised
take takes took tell tells told trust trusts trusted use uses used visit visits visited want wants wanted
warn warns warned wear wears wore""".split()
NEG_LIC_WORDS = """not never no nobody nothing neither nowhere none hardly rarely seldom barely scarcely
only few if whether unless""".split()
Q_AUX_START_WORDS = "Has Have Had Did Do Does Can Could Will Would Should Is Are Was Were".split()
CLAUSE_CONJ_WORDS = "because when while if though until although but so".split()
NUM_WORDS = "two three four five six seven eight nine ten eleven twelve".split()
TS_EXTRA_WORDS = """once little happy sad scared mom dad mommy daddy bunny toy toys playground
smiled laughed hugged cried whispered shouted""".split()

BIGRAM_RULES = [
    (["= of"], {" the": 1.0, " a": 0.5}),
    (["= in"], {" the": 1.0, " a": 0.6, " front": 0.5, " order": 0.4}),
    (["= on"], {" the": 1.0, " top": 0.5}),
    (["= at"], {" the": 0.9, " least": 0.8, " first": 0.6, " once": 0.5, " home": 0.5}),
    (["= as"], {" a": 1.4, " the": 0.9, " well": 1.2, " an": 0.8}),
    (["= out"], {" of": 2.6, " the": 0.6}),
    (["= up"], {" to": 1.2, " the": 0.8, " in": 0.5, " and": 0.5}),
    (["= back"], {" to": 2.0, " home": 1.0, " in": 0.6, " at": 0.5}),
    (["= away"], {" from": 2.0, ".": 0.8}),
    (["= such"], {" as": 3.4, " a": 1.2}),
    (["= well"], {" as": 1.8}),
    (["= able"], {" to": 4.2}),
    (["= going"], {" to": 3.5}),
    (["= began"], {" to": 3.0}),
    (["= used"], {" to": 2.2, " in": 0.8, " for": 0.8, " as": 0.8}),
    (["= known"], {" as": 3.2, " for": 1.8, " to": 1.0}),
    (["= based"], {" on": 3.5, " in": 1.4}),
    (["= according"], {" to": 4.2}),
    (["= due"], {" to": 4.0}),
    (["= instead"], {" of": 4.0}),
    (["= because"], {" of": 1.6}),
    (["= rather"], {" than": 3.4}),
    (["= more"], {" than": 2.4}),
    (["= less"], {" than": 2.2}),
    (["= fewer"], {" than": 2.6}),
    (["= other"], {" than": 1.5, " hand": 0.8}),
    (["= next"], {" to": 2.4, " day": 1.4}),
    (["= close"], {" to": 2.2}),
    (["= front"], {" of": 3.5}),
    (["= top"], {" of": 3.2}),
    (["= middle"], {" of": 3.2}),
    (["= end"], {" of": 2.5, ".": 0.8}),
    (["= part"], {" of": 2.8}),
    (["= rest"], {" of": 2.8}),
    (["= number"], {" of": 2.6}),
    (["= kind"], {" of": 2.5}),
    (["= sort"], {" of": 2.5}),
    (["= lots"], {" of": 3.5}),
    (["= one"], {" of": 2.2}),
    (["= all"], {" of": 1.3, " the": 1.3}),
    (["= most"], {" of": 1.5}),
    (["= some"], {" of": 1.3}),
    (["= many"], {" of": 1.2}),
    (["= both"], {" of": 1.2, " the": 1.0}),
    (["= can"], {"'t": 2.0, " be": 1.0}),
    (["= would"], {" be": 1.4, " have": 1.0, " like": 1.0}),
    (["= could"], {" be": 1.2, " not": 1.0, " have": 0.9}),
    (["= will"], {" be": 1.4, " have": 0.8}),
    (["= should"], {" be": 1.4, " have": 0.9}),
    (["= may"], {" be": 1.8, " have": 1.2}),
    (["= might"], {" be": 1.8, " have": 1.2}),
    (["= must"], {" be": 1.8, " have": 1.2}),
    (["= thank"], {" you": 4.0}),
    (["= New"], {" York": 2.4}),
    (["= United"], {" States": 3.5, " Kingdom": 1.8}),
    (["= World"], {" War": 2.8}),
    (["= no"], {" longer": 1.5, " one": 1.8, " more": 1.0, " at": -2.8}),
    (["= even"], {" though": 1.8}),
    (["= of", "p= one"], {" the": 2.8}),
    (["= of", "p= out"], {" the": 2.4}),
    (["= of", "p= part"], {" the": 2.8, " a": 1.2}),
    (["= front", "p= in"], {" of": 4.2}),
    (["= top", "p= on"], {" of": 4.0}),
    (["= well", "p= as"], {" as": 4.0}),
    (["= order", "p= in"], {" to": 4.2}),
    (["= addition", "p= in"], {",": 2.2, "Ġ,": 2.0, " to": 2.5}),
    (["= fact", "p= in"], {",": 2.2, "Ġ,": 2.0}),
    (["= end", "p= the"], {" of": 2.6, ".": 1.2}),
    (["= middle", "p= the"], {" of": 3.4}),
    (["= rest", "p= the"], {" of": 3.2}),
    (["= same", "p= the"], {" time": 3.0, " way": 1.5, " day": 1.2}),
    (["= next", "p= the"], {" day": 2.8, " morning": 1.4, " year": 1.4}),
    (["= first", "p= the"], {" time": 2.4}),
    (["= other", "p= each"], {".": 1.5, ",": 1.0, "Ġ.": 1.0}),
    (["= other", "p= the"], {" hand": 2.4, " side": 1.8}),
    (["= then", "p= from"], {" on": 3.2}),
    (["= ever", "p= happily"], {" after": 4.5}),
    (["= after", "p= ever"], {".": 3.0}),
    (["= like", "p= would"], {" to": 3.4}),
    (["= United", "p= the"], {" States": 3.6, " Kingdom": 2.0}),
    (["= New", "p= in"], {" York": 3.4}),
    (["= little", "p= a"], {" girl": 2.0, " boy": 2.0, " bit": 1.8}),
    (["= much", "p= so"], {" that": 1.5, ".": 1.2}),
    (["= much", "p= very"], {".": 1.5, ",": 1.0}),
    (["= more", "p= no"], {" than": 2.8}),
    (["='t", "p= didn"], {" know": 1.4, " want": 1.4, " have": 1.2, " like": 1.2}),
    (["='t", "p= don"], {" know": 1.4, " want": 1.4, " have": 1.2, " worry": 1.4}),
    (["='t", "p= couldn"], {" believe": 1.5, " find": 1.5, " see": 1.2, " help": 1.2}),
    (["='t", "p= wouldn"], {" be": 1.8, " have": 1.2}),
    (["='t", "p= can"], {" believe": 1.5, " wait": 1.5, " see": 1.2}),
    (["= to", "p= used"], {" be": 1.8, "c:VB": 1.5}),
    (["= to", "p= going"], {" be": 1.8, "c:VB": 1.8}),
    (["= to", "p= able"], {"c:VB": 2.0}),
    (["= to", "p= wanted"], {"c:VB": 2.0}),
    (["= to", "p= decided"], {"c:VB": 2.0}),
    (["= to", "p= tried"], {"c:VB": 2.0}),
    (["=9", "p=1"], {"c:DG": 1.6}),
    (["=0", "p=2"], {"0": 1.0, "1": 1.2, "c:DG": 1.4}),
    (["APOS_S", "p:PRON_SG"], {"c:ING": 1.2, "c:ADJ": 1.0, " a": 1.2, " not": 1.2, " been": 1.2, " going": 1.2, " very": 1.0}),
]

STATE_L5_RULES = [
    ("subj_num_gain", ["s:SG_SUBJ"], {
        " is": 0.9, " was": 0.9, " has": 0.9, " does": 0.8, " doesn": 0.8, " isn": 0.8, " wasn": 0.8, " hasn": 0.8,
        "c:V3SG": 0.9,
        " are": -0.9, " were": -0.9, " have": -0.8, " do": -0.6, " don": -0.8, " aren": -0.9, " weren": -0.9, " haven": -0.8,
        "c:VB": -0.7,
    }),
    ("subj_num_gain", ["s:!SG_SUBJ"], {
        " are": 0.9, " were": 0.9, " have": 0.9, " do": 0.7, " don": 0.8, " aren": 0.9, " weren": 0.9, " haven": 0.8,
        "c:VB": 0.8,
        " is": -0.9, " was": -0.9, " has": -0.9, " does": -0.8, " doesn": -0.8, " isn": -0.9, " wasn": -0.9, " hasn": -0.9,
        "c:V3SG": -0.9,
    }),
    ("pp_override_gain", ["PL", "s:PP", "s:SG_SUBJ"], {
        " is": 2.4, " was": 2.4, " has": 2.4, " does": 2.0, " doesn": 2.2, " isn": 2.2, " wasn": 2.2, " hasn": 2.2,
        "c:V3SG": 2.4,
        " are": -2.4, " were": -2.4, " have": -2.2, " do": -1.6, " don": -2.0, " aren": -2.2, " weren": -2.2, " haven": -2.2,
        "c:VB": -2.0,
    }),
    ("pp_override_gain", ["SG", "s:PP", "s:!SG_SUBJ"], {
        " are": 2.4, " were": 2.4, " have": 2.2, " do": 1.6, " don": 2.0, " aren": 2.4, " weren": 2.4, " haven": 2.2,
        "c:VB": 2.0,
        " is": -2.2, " was": -2.2, " has": -2.2, " does": -1.8, " doesn": -2.0, " isn": -2.2, " wasn": -2.2, " hasn": -2.2,
        "c:V3SG": -2.2,
    }),
    ("pp_override_gain", ["CC", "s:PP", "s:!SG_SUBJ"], {
        " are": 2.4, " were": 2.4, " have": 2.2, " don": 2.0, " aren": 2.4, " weren": 2.4, " haven": 2.2, "c:VB": 1.8,
        " is": -2.0, " was": -2.0, " has": -2.0, "c:V3SG": -2.0,
    }),
    ("anaphor_gain", ["s:SG_SUBJ"], {" himself": 0.6, " herself": 0.6, " itself": 0.6, " themselves": -1.8}),
    ("anaphor_gain", ["s:!SG_SUBJ"], {" themselves": 2.2, " himself": -1.8, " herself": -1.8, " itself": -1.8}),
    ("anaphor_gain", ["VB", "s:FEM"], {" herself": 2.2, " himself": -2.2, " her": 0.8, " him": -0.8, " his": -0.8}),
    ("anaphor_gain", ["VB", "s:!FEM"], {" himself": 2.2, " herself": -2.2, " him": 0.8, " his": 0.8, " her": -0.8}),
    ("anaphor_gain", ["V3SG", "s:FEM"], {" herself": 2.2, " himself": -2.2, " her": 0.8, " him": -0.8, " his": -0.8}),
    ("anaphor_gain", ["V3SG", "s:!FEM"], {" himself": 2.2, " herself": -2.2, " him": 0.8, " his": 0.8, " her": -0.8}),
    ("anaphor_gain", ["ING", "s:FEM"], {" herself": 2.0, " himself": -2.0, " her": 0.8, " him": -0.8}),
    ("anaphor_gain", ["ING", "s:!FEM"], {" himself": 2.0, " herself": -2.0, " him": 0.8, " her": -0.8}),
    ("anaphor_gain", ["PREP", "s:FEM"], {" herself": 1.8, " himself": -1.8}),
    ("anaphor_gain", ["PREP", "s:!FEM"], {" himself": 1.8, " herself": -1.8}),
    ("anaphor_gain", ["TO", "s:FEM"], {" herself": 1.8, " himself": -1.8}),
    ("anaphor_gain", ["TO", "s:!FEM"], {" himself": 1.8, " herself": -1.8}),
    ("npi_gain", ["s:NEG"], {" ever": 4.2, " anymore": 2.0, " yet": 1.2, " any": 0.9, " anything": 1.2, " anyone": 1.2}),
    ("npi_gain", ["NOT"], {" ever": 2.5, " any": 0.8}),
    ("npi_gain", ["NEG_T"], {" ever": 2.5, " any": 0.8}),
    ("aux_part_gain", ["s:AUX"], {"c:PART": 2.2, "c:PAST": -2.4}),
    ("there_gain", ["BE", "s:THERE"], {
        " a": 1.5, " an": 1.0, " some": 1.0, " no": 1.2, " many": 1.0, " several": 0.8, " few": 0.8,
        " every": -2.4, " each": -2.4, " all": -2.0, " most": -2.0, " both": -2.0,
    }),
    ("there_gain", ["THERE"], {
        " seems": 1.5, " seemed": 1.5, " appears": 1.2, " appeared": 1.2, " happens": 1.0, " happened": 1.0,
        " tried": -1.8, " wanted": -1.8, " hoped": -1.5, " decided": -1.5,
    }),
    ("dom_gain", ["s:WT"], {
        "c:SPP": 1.2, "c:PNP": -1.2, "c:DG": 0.8, "c:CC": 0.4,
        " of": 0.4, " in": 0.4, " the": 0.3, " by": 0.4, " as": 0.4, " which": 0.5, " also": 0.4,
        " were": 0.3, " are": 0.3, " is": 0.3, " been": 0.4, "Ġ=": 0.8, "Ġ(": 0.6, "Ġ)": 0.6,
        'Ġ"': -1.8, '."': -2.0, ',"': -2.0, "!": -2.0, "?": -1.5, "'t": -1.2,
        " said": -1.5, " asked": -1.5, " little": -1.0, " happy": -1.2, " sad": -1.2, " mom": -1.5, " girl": -1.0, " boy": -1.0,
    }),
    ("dom_gain", ["s:!WT"], {
        "c:PNP": 1.0, "c:SPP": -1.5, "c:DG": -1.2,
        'Ġ"': 0.8, '."': 0.8, ',"': 0.8, "!": 0.6, "'t": 0.5,
        " he": 0.4, " she": 0.4, " they": 0.4, " her": 0.4, " his": 0.4, " said": 0.8, " was": 0.3,
        " very": 0.5, " so": 0.4, " little": 0.6, " happy": 0.6, " day": 0.4,
        "Ġ=": -2.5, "Ġ@": -2.5, "Ġ(": -2.0, "Ġ)": -2.0, " which": -0.8,
    }),
]

BLIMP_L6_RULES = [
    (["SG"], {"c:V3SG": 1.4, "c:VB": -1.2}),
    (["CC"], {"c:V3SG": 1.4, "c:VB": -1.2}),
    (["PRON_SG"], {"c:V3SG": 1.8, "c:VB": -1.5}),
    (["PL"], {"c:VB": 1.4, "c:V3SG": -1.6}),
    (["PRON_PL"], {"c:VB": 1.4, "c:V3SG": -1.6}),
    (["PRON_I"], {"c:VB": 1.2, "c:V3SG": -1.6}),
    (["TO"], {"c:V3SG": -2.0}),
    (["MODAL"], {"c:V3SG": -2.0}),
    (["NEG_T"], {"c:V3SG": -2.0}),
    (["THAT"], {"c:PL": -1.0, "c:SG": 0.5}),
    (["ADJ", "p:DET_SG"], {"c:SG": 1.4, "c:PL": -1.8}),
    (["ADJ", "p:THAT"], {"c:SG": 1.0, "c:PL": -1.4}),
    (["ADJ", "p:DET_PL"], {"c:PL": 1.8, "c:SG": -1.5, " ones": 1.2}),
    (["ADJ", "p:NUM_W"], {"c:PL": 1.5, "c:SG": -1.2, " ones": 1.5}),
    (["DET"], {"c:ADJ": 0.8, "c:V3SG": -1.6}),
    (["DET_SG"], {"c:ADJ": 0.8, "c:V3SG": -1.8}),
    (["DET_PL"], {"c:ADJ": 0.8, "c:V3SG": -1.6}),
    (["ADV", "p:DET"], {"c:PART": 1.2, "c:PAST": -2.0}),
    (["ADV", "p:DET_SG"], {"c:PART": 1.2, "c:PAST": -2.0}),
    (["ADV", "p:DET_PL"], {"c:PART": 1.2, "c:PAST": -2.0}),
    (["BE_SG"], {"c:INTR": -2.0, "c:ADJ": 0.8}),
    (["BE_PL"], {"c:INTR": -2.0, "c:ADJ": 0.8}),
    (["BE"], {"c:INTR": -2.0, "c:ADJ": 0.8}),
    (["INTR"], {
        " the": -1.4, " a": -1.4, " an": -1.4, " him": -1.8, " her": -1.4, " them": -1.8, " it": -1.4,
        " by": -1.2, ".": 1.0, " in": 0.6, " at": 0.6, " on": 0.5, " to": 0.5, " from": 0.5,
    }),
    (["TRANS"], {
        " the": 1.0, " a": 0.8, " an": 0.6, " him": 1.0, " her": 1.0, " them": 1.0, " it": 0.9,
        " his": 0.6, " their": 0.5, ".": -1.4,
    }),
    (["ADJ"], {
        " two": -2.0, " three": -2.0, " four": -2.0, " five": -2.0,
        " six": -2.0, " seven": -2.0, " eight": -2.0, " nine": -2.0, " ten": -2.0,
        "c:SG": 0.7, "c:PL": 0.6,
    }),
    (["=Whose"], {"c:CL": 2.2, "c:ADJ": 1.0, " did": -2.0, " do": -2.0, " does": -2.0, " was": -2.0,
                  " is": -2.0, " are": -2.0, " were": -2.0, " has": -2.0, " have": -2.0, " will": -2.0, " would": -2.0, " can": -2.0, " could": -2.0}),
    (["=Which", "NS"], {" did": -1.5, " do": -1.5, " does": -1.5, " was": -1.2, " were": -1.2, " has": -1.2, " have": -1.2, " would": -1.5}),
    (["=Who", "NS"], {" did": 1.2, " does": 1.0, " do": 0.8, " was": 1.0, " is": 1.0, " has": 1.0,
                      " the": -1.8, " a": -1.8, " this": -1.6, " that": -1.4, " these": -1.6, " those": -1.6,
                      " he": -1.6, " she": -1.6, " they": -1.6}),
    (["=Where", "NS"], {" did": 1.4, " do": 1.2, " does": 1.2, " is": 1.2, " are": 1.2, " was": 1.0, " were": 1.0,
                        " the": -1.5, " a": -1.5, " he": -1.2, " she": -1.2, " they": -1.2}),
    (["=Why", "NS"], {" did": 1.4, " do": 1.2, " does": 1.2, " is": 1.2, " are": 1.2, " was": 1.0, " would": 1.0,
                      " the": -1.5, " a": -1.5, " he": -1.2, " she": -1.2, " they": -1.2}),
    (["PX"], {"c:FR": 1.2, "c:FWW": -2.2, "c:CL": -1.8, "c:CC": -2.2, "c:DG": -2.0}),
    (["CPX"], {"c:FR": 1.0, "c:FWW": -2.2, "c:CL": -1.8, "c:CC": -1.2, "c:DG": -2.0}),
    (["CL"], {"c:FR": -0.35}),
]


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
    out_deg = np.zeros(V, dtype=np.int32)
    np.add.at(out_deg, A, 1)
    np.add.at(out_deg, B, 1)
    use_pfix = bool(hp.get("prior_fix_on", 0))
    F = prior_features(toks, out_deg=out_deg, fix_prior=use_pfix)
    ranks = np.arange(V, dtype=np.float64)
    lp = -hp["pr_a"] * np.log(hp["pr_r0"] + ranks) + hp["pr_kres"] * res
    pr_weights = hp["pr_w_fixed"] if use_pfix else hp["pr_w"]
    for k, w in pr_weights.items():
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
    use_lfix = bool(hp.get("lex_fix_on", 0))
    use_l45 = bool(hp.get("l45_state_on", 0))
    irr_words = IRREGULAR_PLURALS + (IRREGULAR_PLURALS_EXTRA if use_lfix else [])
    irr = {vocab["Ġ" + w] for w in irr_words if "Ġ" + w in vocab}
    vb_words = BASE_VERBS + (BASE_VERBS_EXTRA if use_lfix else [])
    vb_set = {vocab["Ġ" + w] for w in vb_words if "Ġ" + w in vocab}
    past_words = PAST_IRR + (PAST_IRR_EXTRA if use_lfix else [])
    part_words = PART_IRR + (PART_IRR_EXTRA if use_lfix else [])
    past_set = {vocab["Ġ" + w] for w in past_words if "Ġ" + w in vocab}
    part_set = {vocab["Ġ" + w] for w in part_words if "Ġ" + w in vocab}
    v3sg_set = {vocab["Ġ" + w] for w in VERB_3SG_LIST if "Ġ" + w in vocab}
    adj_set = {vocab["Ġ" + w] for w in ADJECTIVES_LIST if "Ġ" + w in vocab}
    intr_set = {vocab["Ġ" + w] for w in INTRANSITIVE_VERBS if "Ġ" + w in vocab}
    trans_set = {vocab["Ġ" + w] for w in TRANSITIVE_VERBS if "Ġ" + w in vocab}

    VBm = arr(lambda i, t: i in vb_set)
    PASTm = arr(lambda i, t: i in past_set)
    PARTm = arr(lambda i, t: i in part_set)
    V3SGm = arr(lambda i, t: i in v3sg_set)
    ADJm = arr(lambda i, t: i in adj_set or (re.fullmatch(r"Ġ[a-z]{5,}", t) is not None and t[1:].endswith(("ful", "less", "ous", "ive", "able", "ible")))) & CLm
    INTRm = arr(lambda i, t: i in intr_set)
    TRANSm = arr(lambda i, t: i in trans_set)

    EDm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ed", t)) & CLm
    INGm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ing", t)) & CLm
    LYm = arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}ly", t)) & CLm
    if use_lfix:
        PLm = (arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}[^s]s", t) is not None and not t[1:].endswith(PL_SUFFIX_EXC) and t[1:] not in PL_WORD_EXC) | arr(lambda i, t: i in irr)) & CLm & ~V3SGm & ~ADJm
        SGm = CLm & ~PLm & ~EDm & ~INGm & ~LYm & ~VBm & ~V3SGm & ~PASTm & ~PARTm & ~ADJm & ~INTRm & ~TRANSm
    else:
        PLm = (arr(lambda i, t: re.fullmatch(r"Ġ[a-z]{2,}[^s]s", t)) | arr(lambda i, t: i in irr)) & CLm
        SGm = CLm & ~PLm & ~EDm & ~INGm & ~LYm

    FRm = arr(lambda i, t: re.fullmatch(r"[a-z]+", t)) & ~is_fw
    FCm = arr(lambda i, t: re.fullmatch(r"[A-Z][a-z]+", t)) & ~is_fw
    DGm = arr(lambda i, t: re.fullmatch(r"Ġ?[0-9]+", t))
    PUm = arr(lambda i, t: re.fullmatch(r"Ġ?[!-/:-@\[-`{-~]+", t)) & ~is_fw
    WSm = arr(lambda i, t: re.fullmatch(r"[ĠĊĉ]+", t))
    NAm = arr(lambda i, t: (not _is_ascii_bpe(t)) if use_lfix else ((not t.isascii()) and re.fullmatch(r"[ĠĊĉ]+", t) is None)) & ~is_fw
    SPPm = arr(lambda i, t: t in ("Ġ,", "Ġ.", "Ġ;", "Ġ:", "Ġ)", "Ġ!", "Ġ?", "Ġ'", "Ġ@"))
    PNPm = arr(lambda i, t: t in (",", ".", ";", ":", ")", "!", "?", '."', ',"', '!"', '?"', "'s", "'t", "'", "'m", "'re", "'ll", "'d", "'ve"))

    def _is_vow(t):
        if not re.fullmatch(r"Ġ[A-Za-z]+", t):
            return False
        low = t[1:].lower()
        if low in VOWEL_EXC_CONS:
            return False
        if low in VOWEL_EXC_VOWEL:
            return True
        return low[0] in "aeiou"

    VOWm = arr(lambda i, t: _is_vow(t))
    out_cls = {"VB": VBm, "PAST": PASTm, "PART": PARTm, "SPP": SPPm, "PNP": PNPm, "CL": CLm, "CC": CCm, "PL": PLm, "SG": SGm, "ED": EDm, "ING": INGm, "LY": LYm, "FR": FRm,
               "FC": FCm, "NS": alpha_ns, "SP": alpha_sp, "DG": DGm, "PU": PUm, "WS": WSm, "NA": NAm,
               "FWW": arr(lambda i, t: i in fw_word), "FWP": arr(lambda i, t: i in fw_punct), "PX": PXm, "CPX": CPXm}
    if use_lfix or use_l45:
        out_cls.update({"VOW": VOWm, "V3SG": V3SGm, "ADJ": ADJm, "INTR": INTRm})
    NC = len(out_cls)
    cls_names = list(out_cls)

    # input categories
    feat_in = {}
    for c, s in cat_tokens.items():
        a = np.zeros(V, bool)
        a[list(s)] = True
        feat_in[c] = a
    for c in ("CL", "CC", "PL", "SG", "ED", "ING", "LY", "FR", "FC", "PX", "CPX", "VB", "PAST"):
        feat_in[c] = out_cls[c]
    feat_in["DIGIT"] = DGm
    if use_lfix:
        fem = {vocab[f] for w in (FEMALE_NAMES + FEMALE_NOUNS_SG) for f in ("Ġ" + w, "Ġ" + w.lower(), "Ġ" + w.capitalize(), w, w.capitalize()) if f in vocab}
        masc = {vocab[f] for w in (MALE_NAMES + MALE_NOUNS_SG) for f in ("Ġ" + w, "Ġ" + w.lower(), "Ġ" + w.capitalize(), w, w.capitalize()) if f in vocab}
    else:
        fem = {vocab[f] for w in FEMALE_NAMES for f in ("Ġ" + w, w) if f in vocab}
        masc = {vocab[f] for w in MALE_NAMES for f in ("Ġ" + w, w) if f in vocab}
    feat_in["FEM"] = arr(lambda i, t: i in fem)
    feat_in["MASC"] = arr(lambda i, t: i in masc)
    bos = np.zeros(V, bool)
    bos[eos] = True
    feat_in["BOS"] = bos
    rank = np.empty(V, dtype=np.int64)
    rank[np.argsort(-lp, kind="stable")] = np.arange(V)
    all_content = CLm | CCm | FRm | FCm | PXm | CPXm
    co1_mask = all_content & (rank >= hp.get("co1_rank", hp["content_rank"]))
    content = all_content & (rank >= hp["content_rank"])
    feat_in["content"] = content
    feat_in["name"] = (CCm | FCm | CPXm) & (rank >= hp["content_rank"])
    feat_in["lower"] = (CLm | FRm | PXm) & (rank >= hp["content_rank"])
    feat_in["rare"] = all_content & (rank >= hp.get("rare_rank", 1800))

    if use_l45 or use_lfix:
        feat_in["NS"] = alpha_ns
        feat_in["V3SG"] = V3SGm
        feat_in["ADJ"] = ADJm
        feat_in["INTR"] = INTRm
        feat_in["TRANS"] = TRANSm
        neg_lic_ids = {vocab[f] for w in NEG_LIC_WORDS for f in ("Ġ" + w, "Ġ" + w.capitalize(), w.capitalize()) if f in vocab}
        feat_in["NEG_LIC"] = arr(lambda i, t: i in neg_lic_ids)
        q_aux_ids = {vocab[w] for w in Q_AUX_START_WORDS if w in vocab}
        feat_in["Q_AUX_START"] = arr(lambda i, t: i in q_aux_ids)
        cl_conj_ids = {vocab[f] for w in CLAUSE_CONJ_WORDS for f in ("Ġ" + w, "Ġ" + w.capitalize(), w.capitalize()) if f in vocab}
        feat_in["CLAUSE_CONJ"] = arr(lambda i, t: i in cl_conj_ids)
        num_ids = {vocab[f] for w in NUM_WORDS for f in ("Ġ" + w, "Ġ" + w.capitalize(), w.capitalize()) if f in vocab}
        feat_in["NUM_W"] = arr(lambda i, t: i in num_ids)
        wt_cue_m = feat_in["WT_EQ"] | feat_in["WT_AT"] | feat_in["WT_ATSEP"] | feat_in["SPPT"] | feat_in["PAREN_OPEN"]
        ts_word_ids = {vocab[f] for w in TS_EXTRA_WORDS for f in ("Ġ" + w, "Ġ" + w.capitalize(), w.capitalize()) if f in vocab}
        ts_cue_m = (feat_in["QOPEN"] | feat_in["QCLOSE"] | feat_in["QCLOSE_COMMA"] | feat_in["SAID"] | arr(lambda i, t: i in ts_word_ids)) & ~wt_cue_m
        feat_in["WT_CUE"] = wt_cue_m
        feat_in["TS_CUE"] = ts_cue_m
        feat_in["PART"] = PARTm

    in_names = list(feat_in)
    NI = len(in_names)
    prev_used = {"content", "name", "lower"}
    for conds, _ in RULES:
        prev_used |= {c[2:] for c in conds if c.startswith("p:")}
    if use_l45:
        for conds, _ in BIGRAM_RULES + BLIMP_L6_RULES:
            prev_used |= {c[2:] for c in conds if c.startswith("p:")}
        for _, conds, _ in STATE_L5_RULES:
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
    n_extra_states = 6 if use_l45 else 0
    max_fwo_safe = min(
        hp["max_fwo"],
        D - (1 + 1 + NC + 2 * hp["code_dim"] + NI + hp["prev_dim"] + NPI + 3 + n_extra_states + 2),
    )
    fw_tokens = fw_tokens[:max_fwo_safe]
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
    if use_l45:
        PP_MOD = L.alloc("pp_mod", 1).start
        AUX_STATE = L.alloc("aux_state", 1).start
        THERE_S = L.alloc("there_s", 1).start
        DOM_WT = L.alloc("dom_wt", 1).start
        SUBJ_NUM = L.alloc("subj_num", 1).start
        NEG_STATE = L.alloc("neg_state", 1).start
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
    copyw = torch.from_numpy((co1_mask * rarity).astype(np.float32))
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
            smap = {"INQ": INQ, "WTP": PST, "FEM": GEN}
            if use_l45:
                smap.update({"PP": PP_MOD, "AUX": AUX_STATE, "THERE": THERE_S, "WT": DOM_WT, "SG_SUBJ": SUBJ_NUM, "NEG": NEG_STATE})
            v[smap[name.lstrip("!")]] = (-1.0 if neg else 1.0) * xs(S_F)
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

    # ---------------- layer 2 MLP: content-word self-repetition penalty ----------------
    if hp.get("self_rep_pen", 0.0) > 0.0:
        srp = hp["self_rep_pen"]
        for i in range(DC):
            g_sr = torch.zeros(D)
            g_sr[ONE] = G0 / SQ
            u_sr = torch.zeros(D)
            u_sr[CO2.start + i] = 1.0 / (SQ * S_I)
            d_sr = torch.zeros(D)
            d_sr[CO1.start + i] = -srp * U / SG0
            mlp_unit(2, g_sr, u_sr, d_sr)

    # Dynamic monotonic RoPE frequency bands (valid over 256 tokens without wrap-around)
    rope_base = cfg["rope_parameters"]["rope_theta"]
    rope_dim = int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"])
    inv_freq = [1.0 / (rope_base ** (2.0 * m / rope_dim)) for m in range(rope_dim // 2)]
    rope_rec = [m for m, w in enumerate(inv_freq) if 0.0035 <= w <= 0.0125] or [9, 10, 11]
    rope_doc = [m for m, w in enumerate(inv_freq) if 0.0010 <= w <= 0.0050] or [11, 12, 13]
    rope_all = sorted(set(rope_rec) | set(rope_doc))

    # ---------------- layer 3 attention: 1-gram induction head ----------------
    if hp["ind_on"]:
        pa = "model.layers.3.self_attn."
        hdim = 256
        for i in range(DP):
            W[pa + "q_proj.weight"][64 + i, CO2.start + i] = code_read
            W[pa + "k_proj.weight"][64 + i, PREV.start + i] = 1.0 / (SQ * PREV_E)
        sink = 64 + DP
        W[pa + "q_proj.weight"][sink, ONE] = math.sqrt(DP) / SQ * hp["ind_sink"]
        W[pa + "k_proj.weight"][sink, FI.start + in_names.index("BOS")] = xs(S_F) * math.sqrt(DP)
        if hp.get("ind_recency", 0.0) > 0:
            for m in rope_doc:
                W[pa + "q_proj.weight"][m, ONE] = hp["ind_recency"] / SQ
                W[pa + "k_proj.weight"][m, ONE] = hp["ind_recency"] / SQ
        if hp.get("ind_stop_damp", 0.0) > 0:
            W[pa + "q_proj.weight"][hdim:2 * hdim, ONE] = 2.8 / SQ
            for sc in ("DET", "PREP", "COMMA", "END", "CONJ"):
                W[pa + "q_proj.weight"][hdim:2 * hdim, FI.start + in_names.index(sc)] = -hp["ind_stop_damp"] * xs(S_F)
        else:
            W[pa + "q_proj.weight"][hdim:2 * hdim, ONE] = 10.0 / SQ
        W[pa + "q_norm.weight"][:] = hp["ind_qk"] - 1.0
        W[pa + "k_norm.weight"][:] = hp["ind_qk"] - 1.0
        for i in range(DC):
            W[pa + "v_proj.weight"][i, CO2.start + i] = xs(S_I)
        W[pa + "o_proj.weight"][CO1, 0:DC] = torch.eye(DC) * (hp["ind_gain"] * U)
        W[pa + "o_proj.weight"][FWO, 0:DC] = torch.from_numpy(fw_codes) * (hp["ind_fw"] * U)

    # ---------------- Agent 2: Layers 4-5 State Heads + Bigram/BLiMP MLP Rules ----------------
    def emit_rule(layer, conds, boosts, rule_gain):
        if not boosts or rule_gain == 0.0:
            return
        for c in conds:
            if c.lstrip("p").startswith("=") and tokform(c.lstrip("p")[1:]) not in vocab:
                return
        gate = torch.zeros(D)
        for c in conds:
            gate += ALPHA * cond_vec(c)
        gate[ONE] -= ALPHA * (len(conds) - 0.5) / SQ
        down = torch.zeros(D)
        for k, b in boosts.items():
            if k.startswith("c:"):
                if k[2:] in cls_names:
                    down[CLS.start + cls_names.index(k[2:])] += U * b * rule_gain / SA
            else:
                t = vocab.get(tokform(k))
                if t is None:
                    continue
                if t in fw_index:
                    down[FWO.start + fw_index[t]] += U * b * rule_gain / SA
                elif copyw[t] > 0.0:
                    down[CO1] += torch.from_numpy(codes[t]) * (U * b * rule_gain / (SA * float(copyw[t])))
        if down.abs().max().item() > 0.0:
            mlp_unit(layer, gate, one, down)

    def ballast_latch_head(
        layer, h, out_dim,
        pos_cats=(), neg_cats=(), reset_cats=(),
        idle_b=-14.0, write_b=24.0, reset_b=56.0,
        block_state_dim=None, block_w=28.0,
    ):
        p = lin(layer)
        lin_head(layer, h, "none")
        W[p + "in_proj_b.weight"][h, ONE] = idle_b / SQ
        if block_state_dim is not None:
            W[p + "in_proj_b.weight"][h, block_state_dim] = -block_w * xs(S_F)
        for cat in pos_cats:
            k = FI.start + in_names.index(cat)
            W[p + "in_proj_b.weight"][h, k] += write_b * xs(S_F)
            W[p + "in_proj_qkv.weight"][VB + h * 128 + 0, k] += 8.0 * xs(S_F)
        for cat in neg_cats:
            k = FI.start + in_names.index(cat)
            W[p + "in_proj_b.weight"][h, k] += write_b * xs(S_F)
            W[p + "in_proj_qkv.weight"][VB + h * 128 + 64, k] += 8.0 * xs(S_F)
        for cat in reset_cats:
            k = FI.start + in_names.index(cat)
            W[p + "in_proj_b.weight"][h, k] += reset_b * xs(S_F)
        W[p + "in_proj_qkv.weight"][VB + h * 128 + 127, ONE] = 8.0 / SQ
        for ch in (0, 64, 127):
            W[p + "conv1d.weight"][VB + h * 128 + ch, 0, 3] = 1.0
        W[p + "out_proj.weight"][out_dim, h * 128 + 0] = S_F / (8.0 * SG0)
        W[p + "out_proj.weight"][out_dim, h * 128 + 64] = -S_F / (8.0 * SG0)

    if use_l45:
        b_dec = math.log(0.25 / 0.75)
        ballast_latch_head(4, 0, PP_MOD, pos_cats=("PREP", "TO", "WH", "THAT"), reset_cats=("BOS", "END", "NEWLINE", "COMMA", "CLAUSE_CONJ"))
        ballast_latch_head(4, 1, AUX_STATE, pos_cats=("HAVE", "BE_SG", "BE_PL", "BE"), reset_cats=("BOS", "END", "NEWLINE", "PAST", "PART", "ED"), idle_b=b_dec, write_b=16.0, reset_b=16.0)
        ballast_latch_head(4, 2, THERE_S, pos_cats=("THERE",), reset_cats=("BOS", "END", "NEWLINE"), idle_b=b_dec, write_b=16.0, reset_b=16.0)
        dr = hp.get("dom_rate", 0.35)
        ballast_latch_head(4, 3, DOM_WT, pos_cats=("WT_CUE",), neg_cats=("TS_CUE",), reset_cats=("BOS",), idle_b=-14.0, write_b=14.0 + math.log(dr / (1.0 - dr)), reset_b=56.0)

        for conds, boosts in BIGRAM_RULES:
            emit_rule(4, conds, boosts, hp.get("bigram_gain", 1.0))

        ballast_latch_head(5, 0, SUBJ_NUM, pos_cats=("PRON_SG", "SG", "CC", "DET_SG"), neg_cats=("PRON_PL", "PL", "DET_PL"), reset_cats=("BOS", "END", "NEWLINE", "CLAUSE_CONJ"), block_state_dim=PP_MOD, block_w=28.0)
        ballast_latch_head(5, 1, NEG_STATE, pos_cats=("NEG_LIC", "NEG_T", "NEG_STEM", "Q_AUX_START"), reset_cats=("BOS", "END", "NEWLINE"), block_state_dim=PP_MOD, block_w=28.0)

        for gkey, conds, boosts in STATE_L5_RULES:
            emit_rule(5, conds, boosts, hp.get(gkey, 1.0))
        npi_g = hp.get("npi_gain", 1.5)
        if npi_g != 0.0:
            g_npi = torch.zeros(D)
            g_npi[ONE] = G0 / SQ
            d_npi = torch.zeros(D)
            for tok_s, pen in ((" ever", -2.2), (" anymore", -1.2)):
                t = vocab.get(tokform(tok_s))
                if t is not None and t in fw_index:
                    d_npi[FWO.start + fw_index[t]] += U * pen * npi_g / SG0
            if d_npi.abs().max().item() > 0.0:
                mlp_unit(5, g_npi, one, d_npi)

        # Put BLIMP_L6_RULES in Layer 5 MLP as well (parallel read of PFE before Layer 5 MLP zeroes dead scratchpad!)
        emit_rule(5, ["= a", "DET_SG"], {"c:VOW": -1.0}, hp.get("a_an_gain", 2.6))
        emit_rule(5, ["= an", "DET_SG"], {"c:VOW": 1.0}, hp.get("a_an_gain", 2.6))
        for conds, boosts in BLIMP_L6_RULES:
            emit_rule(5, conds, boosts, hp.get("blimp_gain", 1.2))

    # ---------------- Agent 1: Layers 5-15 Multi-Gram Induction & Full-Attn Entity/Rare/Slot Caches ----------------
    g_one = torch.zeros(D)
    g_one[ONE] = G0 / SQ
    DP2 = 48
    PREV2_E = 0.05 / math.sqrt(DP2)
    KEEP_FI = {
        "BOS", "END", "NEWLINE", "COMMA", "QOPEN", "QCLOSE", "QCLOSE_COMMA",
        "SAID", "DET", "DET_SG", "DET_PL", "HER", "PREP", "TO", "CONJ",
        "BE_SG", "BE_PL", "MODAL", "NEG_T", "APOS_S", "ADV", "PRON_SG", "PRON_PL",
        "CL", "CC", "SG", "ED", "VB", "PAST", "FC", "CPX", "content", "name", "lower", "rare",
    }
    dead_fi_idx = [FI.start + k for k, n in enumerate(in_names) if n not in KEEP_FI]
    prev2_slots = (list(range(PFE.start, PFE.stop)) + dead_fi_idx)[:DP2]

    if hp.get("ind2_on", 0):
        assert len(prev2_slots) == DP2
        # Zero dead scratchpad in Layer 5 MLP (happens after Layer 5 MLP reads PFE in parallel!)
        for idx in prev2_slots:
            u_ = torch.zeros(D)
            u_[idx] = -1.0 / (SQ * SG0)
            d_ = torch.zeros(D)
            d_[idx] = 1.0
            mlp_unit(5, g_one, u_, d_)

        # Layer 6 LinAttn head 0: exact t-2 code into PREV2 (conv1d tap 1)
        p6 = lin(6)
        lin_head(6, 0, "full")
        sc2 = PREV2_E * KPM * math.sqrt(DP2 / 64.0) / SG0
        for i in range(DP2):
            for sgn, ch in ((1.0, i), (-1.0, 64 + i)):
                W[p6 + "in_proj_qkv.weight"][VB + ch, CO2.start + i] = sgn * code_read
                W[p6 + "conv1d.weight"][VB + ch, 0, 1] = 1.0
            W[p6 + "out_proj.weight"][prev2_slots[i], i] = sc2
            W[p6 + "out_proj.weight"][prev2_slots[i], 64 + i] = -sc2

        # Layer 7 FullAttn: 2-gram induction (KV0/Q0) + skip-1 induction (KV1/Q4)
        pa7 = "model.layers.7.self_attn."
        W[pa7 + "q_norm.weight"][:] = -1.0
        W[pa7 + "k_norm.weight"][:] = -1.0
        W[pa7 + "q_norm.weight"][64:162] = hp["ind2_qk"] - 1.0
        W[pa7 + "k_norm.weight"][64:162] = hp["ind2_qk"] - 1.0
        for m in rope_doc:
            W[pa7 + "q_norm.weight"][m] = 0.35 * hp["ind2_qk"] - 1.0
            W[pa7 + "k_norm.weight"][m] = 0.35 * hp["ind2_qk"] - 1.0

        if hp["ind2_gain"] > 0 or hp["ind2_fw"] > 0:
            for i in range(DP2):
                W[pa7 + "q_proj.weight"][64 + i, CO2.start + i] = code_read
                W[pa7 + "q_proj.weight"][64 + DP2 + i, PREV.start + i] = 1.0 / (SQ * PREV_E)
                W[pa7 + "k_proj.weight"][64 + i, PREV.start + i] = 1.0 / (SQ * PREV_E)
                W[pa7 + "k_proj.weight"][64 + DP2 + i, prev2_slots[i]] = 1.0 / (SQ * PREV2_E)
            for m in rope_doc:
                W[pa7 + "q_proj.weight"][m, ONE] = 1.2 / SQ
                W[pa7 + "k_proj.weight"][m, ONE] = 1.2 / SQ
            s2 = math.sqrt(2 * DP2)
            W[pa7 + "q_proj.weight"][160, ONE] = s2 * hp["ind2_sink"] / SQ
            W[pa7 + "k_proj.weight"][160, FI.start + in_names.index("BOS")] = s2 * xs(S_F)
            W[pa7 + "k_proj.weight"][161, ONE] = 6.0 / SQ
            W[pa7 + "q_proj.weight"][256:512, ONE] = 10.0 / SQ
            for i in range(DC):
                W[pa7 + "v_proj.weight"][i, CO2.start + i] = xs(S_I)
            W[pa7 + "o_proj.weight"][CO1, 0:DC] = torch.eye(DC) * (hp["ind2_gain"] * U)
            W[pa7 + "o_proj.weight"][FWO, 0:DC] = torch.from_numpy(fw_codes) * (hp["ind2_fw"] * U)

        if hp["skip_ind_gain"] > 0 or hp["skip_ind_fw"] > 0:
            k1, v1 = 256, 256
            q4, g4 = 4 * 512, 4 * 512 + 256
            for i in range(DP2):
                W[pa7 + "q_proj.weight"][q4 + 64 + i, PREV.start + i] = 1.0 / (SQ * PREV_E)
                W[pa7 + "k_proj.weight"][k1 + 64 + i, prev2_slots[i]] = 1.0 / (SQ * PREV2_E)
            for m in rope_doc:
                W[pa7 + "q_proj.weight"][q4 + m, ONE] = 1.0 / SQ
                W[pa7 + "k_proj.weight"][k1 + m, ONE] = 1.0 / SQ
            s1 = math.sqrt(DP2)
            W[pa7 + "q_proj.weight"][q4 + 112, ONE] = s1 * hp["skip_ind_sink"] / SQ
            W[pa7 + "k_proj.weight"][k1 + 112, FI.start + in_names.index("BOS")] = s1 * xs(S_F)
            W[pa7 + "k_proj.weight"][k1 + 113, ONE] = 4.2 / SQ
            W[pa7 + "q_proj.weight"][g4:g4 + 256, ONE] = 3.0 / SQ
            for punc in ("END", "BOS", "COMMA", "NEWLINE"):
                W[pa7 + "q_proj.weight"][g4:g4 + 256, FI.start + in_names.index(punc)] = -3.5 * xs(S_F)
            for i in range(DC):
                W[pa7 + "v_proj.weight"][v1 + i, CO2.start + i] = xs(S_I)
            W[pa7 + "o_proj.weight"][CO1, 4 * 256:5 * 256] = torch.eye(DC) * (hp["skip_ind_gain"] * U)
            W[pa7 + "o_proj.weight"][FWO, 4 * 256:5 * 256] = torch.from_numpy(fw_codes) * (hp["skip_ind_fw"] * U)

    need_caches = bool(hp.get("ent_on", 0) or hp.get("rare_on", 0))
    P1_CUES = [
        "BOS", "END", "NEWLINE", "QOPEN", "QCLOSE", "QCLOSE_COMMA", "COMMA", "SAID",
        "DET", "DET_SG", "DET_PL", "HER", "PREP", "TO", "CONJ", "BE_SG", "BE_PL",
        "APOS_S", "MODAL", "NEG_T",
    ]
    p1_slot = {c: PREV.start + k for k, c in enumerate(P1_CUES)}
    if need_caches:
        for idx in range(PREV.start, PREV.stop):
            u_ = torch.zeros(D)
            u_[idx] = -1.0 / (SQ * SG0)
            d_ = torch.zeros(D)
            d_[idx] = 1.0
            mlp_unit(8, g_one, u_, d_)

        p9 = lin(9)
        lin_head(9, 0, "full")
        for k, n in enumerate(P1_CUES):
            W[p9 + "in_proj_qkv.weight"][VB + k, FI.start + in_names.index(n)] = 8.0 * xs(S_F)
            W[p9 + "conv1d.weight"][VB + k, 0, 2] = 1.0
            W[p9 + "out_proj.weight"][p1_slot[n], k] = S_F / (8.0 / (64.0 / math.sqrt(128.0)) * SG0)
        W[p9 + "in_proj_qkv.weight"][VB + 127, ONE] = 64.0 / SQ
        W[p9 + "conv1d.weight"][VB + 127, 0, 2] = 1.0

    if hp.get("ent_on", 0):
        pa11 = "model.layers.11.self_attn."
        sp11 = (hp["ent_temp"] / 16.0) ** 0.5
        W[pa11 + "q_norm.weight"][:] = -1.0
        W[pa11 + "k_norm.weight"][:] = -1.0
        for m in rope_all:
            W[pa11 + "q_norm.weight"][m] = 0.85 * sp11 - 1.0
            W[pa11 + "k_norm.weight"][m] = 0.85 * sp11 - 1.0
        W[pa11 + "q_norm.weight"][64:67] = sp11 - 1.0
        W[pa11 + "k_norm.weight"][64:67] = sp11 - 1.0

        for m in rope_all:
            W[pa11 + "k_proj.weight"][m, ONE] = 0.25 / SQ
        for cat, wt in (("CC", 2.4), ("FC", 2.4), ("CPX", 1.8)):
            W[pa11 + "k_proj.weight"][64, FI.start + in_names.index(cat)] = wt * xs(S_F)
        for pcat, wt in (("END", -2.2), ("BOS", -2.2), ("NEWLINE", -2.2), ("QOPEN", -1.6)):
            W[pa11 + "k_proj.weight"][64, p1_slot[pcat]] = wt * xs(S_F)
        W[pa11 + "k_proj.weight"][65, FI.start + in_names.index("BOS")] = 2.0 * xs(S_F)
        W[pa11 + "k_proj.weight"][66, ONE] = 1.0 / SQ
        for i in range(DC):
            W[pa11 + "v_proj.weight"][i, CO2.start + i] = xs(S_I)

        ent_cues = [
            ("SAID", 6.5), ("QCLOSE_COMMA", 4.5), ("TO", 4.4), ("PREP", 4.2),
            ("COMMA", 3.6), ("END", 3.6), ("CONJ", 3.4), ("PAST", 3.4), ("ED", 3.2),
            ("QOPEN", 2.8), ("VB", 2.6), ("BE_SG", 2.4),
            ("DET", -3.0), ("DET_SG", -3.5), ("DET_PL", -3.5), ("APOS_S", -3.0),
        ]
        for qh, rope_dims, r_amp, g_bias, gain in (
            (0, rope_doc, 0.15, hp["ent_gate_bias"], hp["ent_gain"]),
            (1, rope_rec, 0.40, hp["ent_gate_bias"] - 0.3, hp["ent_recent_gain"]),
        ):
            if gain <= 0:
                continue
            q0, g0 = qh * 512, qh * 512 + 256
            for m in rope_dims:
                W[pa11 + "q_proj.weight"][q0 + m, ONE] = r_amp / SQ
            W[pa11 + "q_proj.weight"][q0 + 64, ONE] = 1.4 / SQ
            W[pa11 + "q_proj.weight"][q0 + 65, ONE] = 1.4 * hp["ent_sink"] / SQ
            W[pa11 + "q_proj.weight"][g0:g0 + 256, ONE] = g_bias / SQ
            for cue, gw in ent_cues:
                W[pa11 + "q_proj.weight"][g0:g0 + 256, FI.start + in_names.index(cue)] = gw * xs(S_F)
            W[pa11 + "q_proj.weight"][g0:g0 + 256, p1_slot["QCLOSE_COMMA"]] = 2.5 * xs(S_F)
            W[pa11 + "q_proj.weight"][g0:g0 + 256, INQ] = 1.2 * xs(S_F)
            W[pa11 + "o_proj.weight"][CO1, qh * 256:(qh + 1) * 256] = torch.eye(DC) * (gain * U)

        k1, v1 = 256, 256
        for m in rope_all:
            W[pa11 + "k_proj.weight"][k1 + m, ONE] = 0.25 / SQ
        W[pa11 + "k_proj.weight"][k1 + 64, FI.start + in_names.index("content")] = 1.6 * xs(S_F)
        W[pa11 + "k_proj.weight"][k1 + 64, FI.start + in_names.index("rare")] = 1.0 * xs(S_F)
        W[pa11 + "k_proj.weight"][k1 + 65, FI.start + in_names.index("BOS")] = 2.0 * xs(S_F)
        W[pa11 + "k_proj.weight"][k1 + 66, ONE] = 1.0 / SQ
        for i in range(DC):
            W[pa11 + "v_proj.weight"][v1 + i, CO2.start + i] = xs(S_I)

        cnt_cues = [
            ("APOS_S", 4.4), ("DET", 4.2), ("DET_SG", 4.0), ("DET_PL", 4.0), ("HER", 3.6),
            ("PREP", 3.4), ("TO", 3.4), ("MODAL", 3.2), ("NEG_T", 3.2),
            ("BE_SG", 3.0), ("BE_PL", 3.0), ("ADV", 2.8), ("CONJ", 2.6),
            ("PRON_SG", 2.4), ("PRON_PL", 2.4),
        ]
        for qh, rope_dims, r_amp, g_bias, gain in (
            (4, rope_doc, 0.15, hp["cnt_gate_bias"], hp["cnt_gain"]),
            (5, rope_rec, 0.40, hp["cnt_gate_bias"] - 0.3, hp["cnt_recent_gain"]),
        ):
            if gain <= 0:
                continue
            q0, g0 = qh * 512, qh * 512 + 256
            for m in rope_dims:
                W[pa11 + "q_proj.weight"][q0 + m, ONE] = r_amp / SQ
            W[pa11 + "q_proj.weight"][q0 + 64, ONE] = 1.4 / SQ
            W[pa11 + "q_proj.weight"][q0 + 65, ONE] = 1.4 * hp["cnt_sink"] / SQ
            W[pa11 + "q_proj.weight"][g0:g0 + 256, ONE] = g_bias / SQ
            for cue, gw in cnt_cues:
                W[pa11 + "q_proj.weight"][g0:g0 + 256, FI.start + in_names.index(cue)] = gw * xs(S_F)
            W[pa11 + "o_proj.weight"][CO1, qh * 256:(qh + 1) * 256] = torch.eye(DC) * (gain * U)

    if hp.get("rare_on", 0):
        pa15 = "model.layers.15.self_attn."
        sp15 = (hp["rare_temp"] / 16.0) ** 0.5
        W[pa15 + "q_norm.weight"][:] = -1.0
        W[pa15 + "k_norm.weight"][:] = -1.0
        for m in rope_rec:
            W[pa15 + "q_norm.weight"][m] = 0.75 * sp15 - 1.0
            W[pa15 + "k_norm.weight"][m] = 0.75 * sp15 - 1.0
        W[pa15 + "q_norm.weight"][64:85] = sp15 - 1.0
        W[pa15 + "k_norm.weight"][64:85] = sp15 - 1.0

        if hp["rare_gain"] > 0:
            for m in rope_rec:
                W[pa15 + "k_proj.weight"][m, ONE] = 0.20 / SQ
                W[pa15 + "q_proj.weight"][m, ONE] = 0.25 / SQ
            W[pa15 + "k_proj.weight"][64, FI.start + in_names.index("rare")] = 2.4 * xs(S_F)
            W[pa15 + "k_proj.weight"][64, FI.start + in_names.index("SG")] = 0.3 * xs(S_F)
            W[pa15 + "k_proj.weight"][65, FI.start + in_names.index("BOS")] = 2.0 * xs(S_F)
            W[pa15 + "k_proj.weight"][66, ONE] = 1.0 / SQ
            for i in range(DC):
                W[pa15 + "v_proj.weight"][i, CO2.start + i] = xs(S_I)
            W[pa15 + "q_proj.weight"][64, ONE] = 1.4 / SQ
            W[pa15 + "q_proj.weight"][65, ONE] = 1.4 * hp["rare_sink"] / SQ
            W[pa15 + "q_proj.weight"][256:512, ONE] = hp["rare_gate_bias"] / SQ
            for cue, gw in (
                ("DET", 5.2), ("APOS_S", 5.2), ("DET_SG", 4.8), ("DET_PL", 4.8), ("HER", 4.8),
                ("PREP", 3.6), ("TO", 3.2), ("BE_SG", 2.8), ("BE_PL", 2.8), ("SG", 2.8), ("ADV", 2.6),
            ):
                W[pa15 + "q_proj.weight"][256:512, FI.start + in_names.index(cue)] = gw * xs(S_F)
            W[pa15 + "o_proj.weight"][CO1, 0:DC] = torch.eye(DC) * (hp["rare_gain"] * U)

        if hp["cls_ind_gain"] > 0:
            k1, v1 = 256, 256
            q4, g4 = 4 * 512, 4 * 512 + 256
            SLOT_GROUPS = [
                ("DET", "DET_SG", "DET_PL", "HER", "APOS_S"),
                ("PREP", "TO"),
                ("SAID", "QCLOSE_COMMA"),
                ("BE_SG", "BE_PL"),
                ("END", "CONJ", "COMMA"),
                ("MODAL", "NEG_T"),
            ]
            for m in rope_rec:
                W[pa15 + "k_proj.weight"][k1 + m, ONE] = 0.20 / SQ
                W[pa15 + "q_proj.weight"][q4 + m, ONE] = 0.20 / SQ
            for s_idx, group in enumerate(SLOT_GROUPS):
                for cue in group:
                    W[pa15 + "k_proj.weight"][k1 + 68 + s_idx, p1_slot[cue]] = 1.4 * xs(S_F)
                    W[pa15 + "q_proj.weight"][q4 + 68 + s_idx, FI.start + in_names.index(cue)] = 1.4 * xs(S_F)
            W[pa15 + "k_proj.weight"][k1 + 81, ONE] = -1.0 / SQ
            W[pa15 + "k_proj.weight"][k1 + 81, FI.start + in_names.index("BOS")] = 1.0 * xs(S_F)
            W[pa15 + "k_proj.weight"][k1 + 81, FI.start + in_names.index("content")] = 2.2 * xs(S_F)
            W[pa15 + "k_proj.weight"][k1 + 81, FI.start + in_names.index("rare")] = 0.6 * xs(S_F)
            W[pa15 + "q_proj.weight"][q4 + 81, ONE] = 1.2 / SQ
            W[pa15 + "k_proj.weight"][k1 + 65, FI.start + in_names.index("BOS")] = 2.6 * xs(S_F)
            W[pa15 + "k_proj.weight"][k1 + 66, ONE] = 1.0 / SQ
            W[pa15 + "q_proj.weight"][q4 + 65, ONE] = 1.4 * hp["cls_ind_sink"] / SQ
            for i in range(DC):
                W[pa15 + "v_proj.weight"][v1 + i, CO2.start + i] = xs(S_I)
            W[pa15 + "q_proj.weight"][g4:g4 + 256, ONE] = hp["cls_ind_gate_bias"] / SQ
            for group in SLOT_GROUPS:
                for cue in group:
                    W[pa15 + "q_proj.weight"][g4:g4 + 256, FI.start + in_names.index(cue)] = 4.4 * xs(S_F)
            W[pa15 + "o_proj.weight"][CO1, 4 * 256:5 * 256] = torch.eye(DC) * (hp["cls_ind_gain"] * U)

    out = {k: v.to(torch.bfloat16) for k, v in W.items()}
    out["lm_head.weight"] = out["model.embed_tokens.weight"]
    build.info = {"NFW": NFW, "NI": NI, "NC": NC, "dims": L.n, "mlp0": mlp_used.get(0)}
    return out


if __name__ == "__main__":
    import argparse
    from safetensors.torch import save_file

    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="/app/inputs")
    ap.add_argument("--out", default="/app/submission/model.safetensors")
    ap.add_argument(
        "--hp-json",
        default="",
        help="Either a JSON file path or an inline JSON object string of HP overrides.",
    )
    args = ap.parse_args()
    if args.hp_json:
        hp_path = Path(args.hp_json)
        hp_over = json.loads(hp_path.read_text()) if hp_path.is_file() else json.loads(args.hp_json)
    else:
        hp_over = None
    tensors = build(args.inputs, hp_over=hp_over)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out)
    print(json.dumps({"info": build.info, "tensors": len(tensors)}))
