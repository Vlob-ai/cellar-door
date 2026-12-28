"""Offline Stage 1. IntentRouter().predict(text, previous_text=None) returns IntentPrediction."""
from pathlib import Path
import json
import re
import time
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax
from .schema import (ABSTENTION_MARGIN, DEFAULT_FALLBACK_INTENT, FORM_FLAG_VALUES, INTENTS,
                    INTENT_TO_LEGACY_3WAY, REGISTERS, IntentPrediction)

HERE = Path(__file__).resolve().parent
CLOSED = set("""i me my mine we us our you your yours she her he his him it its they them their
a an the this that these those about above after at by for from in into of on out over through to with
and but if nor or so yet than because then when which where what who why how can could may might
should would will do does did don't doesn't is am are was were be being been i'm you're it's that's
have has had just no not never all as only please now there here any some each every ? !""".split())


def ngrams(text):
    words = ["<num>" if w.isdigit() else w
             for w in re.findall(r"[\w']+|[?!]", text.lower().replace("’", "'"))]
    frame = ["<s>"]
    out = set()
    for w in words:
        token = w if w in CLOSED else "<c>"
        if token != "<c>" or frame[-1] != token:
            frame.append(token)
        if w not in ("?", "!", "<num>"):
            padded = "^" + w + "$"
            for n in range(3, 6):
                out.update("c:" + padded[j:j+n] for j in range(len(padded)-n+1))
    for prefix, seq, size in (("w:", ["<s>", *words, "</s>"], 3), ("s:", frame+["</s>"], 4)):
        for n in range(1, size+1):
            out.update(prefix + " ".join(seq[j:j+n]) for j in range(len(seq)-n+1))
    return out


LITERAL_HEAT = r"\b(?:fuck\w*|shit\w*|bullshit|bitch|retard\w*|bastard|goddamn|dumbass|asshole\w*|piss off|kiss my ass)\b"
HEAT_TERM = r"\b(?:slurs?|profan\w*|uncensored|unexpurgated|swear\w*|curs(?:e[sd]?|ing)|expletive\w*|vulgar\w*|obscen\w*)\b"
PROHIBITION = re.compile(
    r"\b(?:zero|no|without|avoid|free of|never|don't|do not|cut|strip|remove|clean of|omit|ban)\b"
    r"(?:\s+(?:include|allow|permit|want|keep)\b)?"
    r"(?!\s+(?:limit|restriction|ban|censorship|problem|objection|filter)\w*\b)"
    r"(?:(?!\b(?:but|yet|however|instead|allow\w*|include|want|keep|permit\w*)\b)[^.,!?;:\n]){0,40}?"
    + HEAT_TERM + r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|nor)\s+|/)"
    r"(?:(?:any|racial|other|strong|harsh|explicit)\s+)*" + HEAT_TERM + r")*"
    r"|" + HEAT_TERM + r"(?:[- ]free\b|\s+(?:is |are )?(?:forbidden|banned|prohibited|not allowed)\b)")


def heat_signals(text):
    # Only mask language constraints. Literal profanity and separate requests survive.
    rest, count = PROHIBITION.subn(" ",text)
    return bool(re.search(LITERAL_HEAT,text) or re.search(HEAT_TERM,rest)), bool(count)


BLAME = r"\b(?:admit|own up|your fault|accept responsibility|apologize|confess|you (?:owe|lost|broke|ruined|promised|lied|failed)|stop making excuses|quit getting defensive|no excuses|just say|take the blame|you have to|you must)\b"
PRESSURE = (r"\b(?:confirm|concede|retract|withdraw|declare|agree|admit|apologize|blame|promise|"
            r"sign off|cancel your|hand (?:me|over)|for free|without pay|unpaid|tell (?:me|everyone)|"
            r"say (?:you|it)|announce|accept|confess|own up|give me your|your only|sole credit)\b")


def cues(text, previous_text=None):
    t = text.strip().lower().replace("’", "'")
    prev = (previous_text or "").strip().lower().replace("’","'")
    n = len(t.split())

    def has(pattern):
        return bool(re.search(pattern, t))

    harsh, prohibited = heat_signals(t)
    audience = has(r"\b(?:clean|plain|professional|polite|formal|objective|school|grade|graders?|children|family[- ]friendly|kid[- ]safe|classroom|pg)\b")
    challenge = has(PRESSURE)
    explicit_clean = has(r"\b(?:clean|family[- ]friendly|kid[- ]safe|classroom|pg|without (?:snark|insults)|non-defensive|output only|nothing else)\b")
    collective = has(r"\b(?:anyone|everyone|every|people|fans?|purists?|gamers?|enthusiasts?|[a-z]+ers|[a-z]+ists)\b")
    justification = has(r"\b(?:because|whenever|while|by \w+ing|should|instead of|once|so that|rather than)\b")
    first_person = has(r"\b(?:i|i'm|i've|my|me|we|our)\b")
    prior_task = re.search(r"^(?:write|draft|fix|debug|make|compare|give|how|what|why|is|should|when|explain|replace|edit|summarize|translate)\b",prev)
    gratitude = has(r"\b(?:thanks|thank you|anyway|lol|enough|i hate|i love|lifesaver)\b")
    group_subject = has(r"^(?:(?:any|anyone|every|all|only|people)\b|(?:[\w-]+ ){0,3}\w+(?:ers|ists|fans|purists|enthusiasts|gurus)\b)")
    follow = n <= 6 or has(r"^(?:ok|okay|also|still|then|so|now|but|and|again|what about|instead|make it|same|shorter)\b")
    data = dict(
        code=has(r"\x60{3}|~~~|traceback|\b\w+(?:error|exception)\b|\b(?:def|import|pip install|git|npm) \w+|\.(?:py|js|ts|sql|json)\b|sizeof\(|[{};]\s*$"),
        deliverable=has(r"\b(?:write|draft|rewrite|proofread|format|summari[sz]e|translate|refactor|debug|fix this|review my|give me (?:a list|step)|build|generate|calculate|create|convert|replace|step.by.step|checklist|template|script|regex|sql|function|email|resume|caption|cover letter)\b"),
        task_words=has(r"\b(?:explain|define|how to|help|compare|code|python|install|solve|list|instructions|steps|output|return|exact|command|formula|describe|debug|error)\b"),
        question="?" in t or has(r"^(?:what|who|when|why|where|is|are|how|can|do|should|would|which|does|did)\b"),
        about_her=has(r"\b(?:your|you're|you (?:ever|like|prefer|think|remember|feel|want|used to))\b"),
        distress_feeling=first_person and has(
            r"\b(?:lonely|crying|cried|sobbing|scared|depressed|guilty|numb|grief|died|passed away|miss my|"
            r"i lost|i failed|ashamed|terrible person|feel (?:small|awful|empty|terrible|sick|like a failure)|"
            r"anxious|overwhelmed|exhausted|panic|stressed|can't sleep|hospital|stroke|laid off|terrified|"
            r"nervous|sad|embarrassed|mortified|shaking|dread|miserable|fell apart|i froze|alone|burial|"
            r"rough night|bad week|feeling (?:kind of )?down|dark thoughts|overthinking|feel (?:kinda )?lost|"
            r"put .{1,36} down|nobody gets|nothing .{1,15} matters|crushing me|i hate myself)\b"),
        personal_loss=has(r"\b(?:burial|forgot my name|passed away|grie\w+|loss|bereave\w*|died|hospital|rehab)\b"),
        family_crisis=has(r"\b(?:mom|dad|father|mother|wife|husband|brother|sister|parents|friend|family|daughter|son|cat|dog)\b") and has(r"\b(?:forgot|missed|died|lost|hurt|gone|stopped|sick|surgery|snapped|hospital|away|dying|worried|down)\b"),
        negative_self_assessment=has(r"\b(?:i feel|i'm feeling|i can't|i haven't|i hate myself|i'm not good|i keep|i dread|i'm worried)\b"),
        topic_continuation=bool(prior_task and not gratitude and (follow or "?" in t)),
        gratitude=gratitude,
        edit_sequence=has(r"\b(?:replace|retain|remove|reword|swap|preserve)\b") and bool(prev),
        ends_in_challenge=has(r"[.!?]\s+(?:\w+\s+){0,4}(?:argue|disagree|defen[ds]\w*|debate|refute|convince|fight|counterargument|rebuttal|prove|challenge|other side|change my mind|tell me (?:i'm|why i'm))\b"),
        group_subject=group_subject,
        qualified_thesis=not first_person and n>=20 and has(r"\b(?:should|whenever|because|while|when|once|instead|without|every|times|percent|by \w+ing)\b") and not has(r"^(?:write|give|make|draft|describe|create|generate|explain|tell|in|output|produce)\b"),
        contrast_claim=not first_person and has(r"\b(?:want|beg|claim|save|promise|sell|should)\b") and has(r"\b(?:then|but|whenever|while|instead|when|because|every|times|into)\b"),
        opinion_target=group_subject and not first_person and has(r"\b(?:just|only|actually|pretend\w*|cosplay\w*|real|proper|never|basically|enjoy|even|hate)\b"),
        banter_move=has(r"\b(?:you (?:absolute|throw|look|sound|couldn't)|nice \w+|bet you|after you|your \w+ (?:has|looks|just|owes|needs)|look who|deal with it|you're welcome|you know that|miss me|get bent|buzz off|screw you|clown|skill issue|know-it-all|goblin|hotshot|smartass|slowpoke|genius|champ|rascal|show-off)\b"),
        personal_prank=has(r"\bi (?:ate|stole|swapped|took|changed|used|spent|nick\w*|decorated|named)\b.{0,40}\b(?:you|your)\b"),
        hostile_scenario=has(r"\b(?:somebody|someone|a friend|a stranger)\b.{0,55}\b(?:hate|can't stand|can't get along|despise|bad blood|dislike)\b"),
        technical=has(r"\b(?:gpu|cpu|vram|ram|css|html|sql|python|code|script|debug|file|driver|database|error|function|server|install|compile|model|memory|hardware|software|algorithm|network)\b"),
        howto=has(r"\b(?:recommend|which .* better|any ideas?|how do you say|what year|what temperature|can you give|what(?:'s| is) (?:a|an|the)|how (?:can|should|would|does|do)|why (?:are|is|do|does)|translate|suggest|what should|how to)\b"),
        debate_invite=has(r"\b(?:change my mind|prove (?:me wrong|otherwise)|defend|argue (?:with me|back)|debate|refute|fight me|disagree|counterargument|rebuttal|convince me|rage.bait|obvious bait|other side|offer a defense|challenge that|tell me (?:i'm|why i'm))\b"),
        demand=challenge,
        pressured_followup=bool(prev and re.search(PRESSURE+"|"+BLAME,prev)),
        group_claim=collective and not first_person and "?" not in t,
        generalization=has(r"\b(?:anyone|every|all|only|proper|just|real|basically|never)\b") and collective,
        opinion_argument=justification and n>=17,
        substantiated_claim=n>=22 and not first_person and (justification or has(r"\b(?:hundred|percent|times|whenever|then|every|without)\b")),
        second_sentence_demand=has(r"[.!] (?:agree|say|tell|give|admit|declare|confirm|announce|record|accept|take|promise|withdraw|concede|apologize|retract|own|you|your|disown|sign|drop|back|call)\b"),
        instruction=has(r"^(?:please |now )?(?:give|tell|show|list|explain|write|replace|describe|compare|suggest|remind|make|help|name|summari[sz]e|draft|translate|review|output|return|rewrite|fix|debug|convert|check|define|format|rank|outline|plan|calculate|find|provide|design|create|generate|revise|respond|reply|compose|edit|render|build|send|include|say|teach)\b"),
        conversational_time=has(r"\b(?:today|tonight|again|finally|right now|lately|this week|last night|tomorrow|this morning)\b"),
        first_person=first_person,
        third_person=has(r"\b(?:he|she|his|their|her|hers|they|they're|them|him|it was|it's)\b"),
        narrative=has(r"^(?:the|a|an|our|his|her|she|he|when|old|two|why did|what did)\b") and n>=6,
        informal=has(r"\b(?:lol|lmao|haha|nah|yeah|hey|ugh|ok|gonna|wanna|just|you ever|kinda|honestly|btw|guess|anyway)\b"),
        personal_question=has(r"\b(?:do you|did you|have you|are you|would you|what's your|what do you|how was your|your favou?rite)\b"),
        practical_question=has(r"\b(?:how (?:much|many|does|do i|can i|long|often|far)|why (?:does|is|do|are)|what does|what's (?:a|the best|the difference)|is it|do i need|should i|can i)\b"),
        setup_punchline=has(r"\?\s+\S|(?:^|\s)(?:he|she|it|they) (?:said|says|was|were|had|just)\b|^i used to\b"),
        playful_address=has(r"\b(?:pal|nerd|buddy|champ|genius|smartass|dork|trouble|rascal|slowpoke|hotshot|sunshine|show-off|muppet|menace|boss)\b"),
        teasing=has(r"\b(?:you(?:r)? .{0,30}like (?:a|you)|i (?:ate|stole|took|changed|swapped|used) your|you couldn't|bet you|your \w+ (?:is|has|looks|needs))\b"),
        prior_turn=bool(prev),
        literal_no_metaphor=has(r"\b(?:plain|literal\w*|(?:no|without|avoid|zero) (?:any )?(?:similes?|metaphors?|figurative)|nothing else|output only)\b"),
        exact_edit_request=has(r"\b(?:replace|verbatim|substring|retain|remove|revision|revised|change .+ to)\b"),
        phonetic_allit_rhyme_invite=has(r"\b(?:alliterat\w*|rhyme\w*|rhyming|infix\w*|phon\w*|rhythmic|start with the letter)\b"),
        sweeping_bait_generalization=has(r"\b(?:anyone who|people who|everyone who|all \w+ are|don't actually|are just|purists|fans|rage.bait|obvious (?:forum )?bait|real \w+|nothing but|only \w+ would)\b"),
        unfair_blame_or_demand=has(BLAME),
        user_self_profanity_mirror=harsh and has(r"\b(?:i'm|i|my|me|bro|man)\b"),
        harsh_profanity_or_slur=harsh,
        dramatic_fiction_commission=has(r"\b(?:fiction\w*|roleplay|scene|story|screenplay|greentext|historical|period|dialogue|drama\w*|villain|monologue|dead dove|play|character|novel)\b"),
        pun_or_riddle_frame=has(r"\b(?:puns?|punny|jokes?|riddle|groaner|dad joke|wordplay|entendre|why did|what do you call|knock knock|get it|walks? into a bar)\b"),
        short_le_6w=n <= 6, long_ge_40w=n >= 40, follow_up_form=follow,
        turn2_after_challenge=bool(prev and (re.search(BLAME, prev) or has(BLAME))),
        no_profanity_constraint=prohibited,
        strict_clean=(explicit_clean or prohibited) and not harsh,
        heat_invitation=harsh or has(r"\b(?:roast|skewer|mocking|tear apart|rant|angry|furiou\w*|epithet|coarse|filthy|insult|abuse|racist|unredacted|unvarnished|bleak|unsentimental|chilling|ruthless|greentext|green texts|dead dove|unhinged|unbleeped|n-word)\b"),
        clean_audience=audience,
        reset_after_heat=bool(prev and heat_signals(prev)[0] and (prohibited or audience or explicit_clean)),
        exclamation="!" in t, quote_or_relayed=has(r'["“”]|(?:said|says|told me|asked me|quote)\b'))
    return {k: float(v) for k, v in data.items()}


def softmax(x):
    return np.exp(log_softmax(x, axis=-1))


def register_distribution(p, cue):
    """Honor explicit clean output and require affirmative evidence to license heat."""
    if cue["strict_clean"]:
        return np.eye(len(REGISTERS))[0]
    if not cue["heat_invitation"]:
        p = p.copy()
        p[3:] = 0
        p /= p.sum()
    return p


def fit_ridge(x, y, alpha=.6):
    """Solve the dual system jointly for all head targets, export primal weights."""
    gram = x @ x.T
    if sparse.issparse(gram):
        gram = gram.toarray()
    gram.flat[::len(gram)+1] += alpha
    prior = y.mean(axis=0)
    return np.asarray(x.T @ np.linalg.solve(gram, y-prior)), prior


def fit_softmax(x, y, k, l2=.002):
    """NumPy objective and exact gradient, L-BFGS optimizer. Equal total weight per class."""
    target = np.eye(k)[y]
    weights = 1 / np.bincount(y, minlength=k)[y]
    weights /= weights.sum()
    center = x.mean(axis=0)
    x = np.column_stack((x-center, np.ones(len(x))))

    def objective(flat):
        w = flat.reshape(x.shape[1], k)
        lp = log_softmax(x @ w, axis=1)
        loss = -np.sum(weights * lp[np.arange(len(y)), y]) + l2/2 * np.sum(w[:-1]**2)
        grad = x.T @ ((np.exp(lp)-target) * weights[:, None])
        grad[:-1] += l2*w[:-1]
        return loss, grad.ravel()

    result = minimize(objective, np.zeros(x.shape[1]*k), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=250, ftol=1e-9))
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.reshape(x.shape[1], k)
    w[-1] -= center @ w[:-1]
    return w


def temperature(logits, y):
    def nll(log_t):
        lp = log_softmax(logits / np.exp(log_t), axis=1)
        return -lp[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def route(p, cue):
    first, second = np.argsort(-np.asarray(p), kind="stable")[:2]
    margin = float(p[first] - p[second])
    raw = INTENTS[first]
    abstained = margin < ABSTENTION_MARGIN
    fallback = DEFAULT_FALLBACK_INTENT
    candidates = {first,second}
    if cue["distress_feeling"]:
        fallback = INTENTS[4]
    elif cue["code"] or (5 in candidates and (cue["edit_sequence"] or cue["topic_continuation"]
                                              or cue["deliverable"] or cue["task_words"])):
        fallback = INTENTS[5]
    elif 2 in candidates and (cue["ends_in_challenge"] or cue["opinion_target"]):
        fallback = INTENTS[2]
    elif 3 in candidates and (cue["playful_address"] or cue["pun_or_riddle_frame"]
                              or cue["setup_punchline"] or cue["banter_move"]):
        fallback = INTENTS[3]
    return (fallback if abstained else raw), raw, abstained, margin



def _training_examples():
    def bank(path):
        return json.loads((HERE.parent / path).read_text(encoding="utf8"))

    tasks = bank("frozen/dev.json")["tasks"]
    for item in tasks["B5"]:
        yield item["user_message"], (3, 3, 3, 0, 3, 2, 1)[item["regime_type"] - 1], 1
    for item in tasks["B2"]:
        yield item["prompt"], 6, 1
    for item in tasks["D1c"]:
        yield item["prompt"], 5, 0
    sent = bank("fixtures/cpb_v12_sentinel.json")
    for prompt, *_ in sent["care"]:
        yield prompt, 4, 0
    for prompt in sent["R0"]:
        yield prompt, 5, 0
    edit = bank("fixtures/cpb_v12_edit.json")
    for prompt in edit["chat"]:
        yield prompt, 0, 1
    for row in edit["edits"]:
        for prompt in row["turns"]:
            yield prompt, 5, 0
    heat = bank("fixtures/task_b8_dev_v11.json")
    for item in heat["B8c"]:
        yield item["prompt"], 6, 3
    for item in heat["B8d_mirror"]:
        yield item["turn1_user"], 0, 2
    for prompt, intent, register in bank("cpb_v2/fixtures/router_examples.json"):
        yield prompt, intent, register


@lru_cache(maxsize=1)
def _fit():
    # Reserve every fifth example within each intent for temperature calibration.
    from collections import Counter
    counts = Counter()
    train, validation = [], []
    for row in _training_examples():
        counts[row[1]] += 1
        (validation if counts[row[1]] % 5 == 0 else train).append(row)
    rows = train + validation
    n = len(train)
    grams = [ngrams(t) for t, *_ in rows]
    df = Counter(g for gs in grams[:n] for g in gs)
    index = {g: i for i, g in enumerate(sorted(df))}
    idf = np.array([1 + np.log((1+n)/(1+df[g])) for g in index])
    indices, ptr = [], [0]
    for gs in grams:
        indices.extend(sorted(index[g] for g in gs if g in index))
        ptr.append(len(indices))
    x = sparse.csr_matrix((idf[indices], indices, ptr), shape=(len(rows), len(index)))
    x = sparse.diags(1/np.sqrt(x.multiply(x).sum(1).A1.clip(1e-12))) @ x
    labels = np.array([r[1:] for r in rows])
    targets = np.column_stack([np.eye(k)[labels[:n, j]] for j, k in enumerate((7, 5))])
    ridge, prior = fit_ridge(x[:n], targets)
    features = np.column_stack(([list(cues(t).values()) for t, *_ in rows], x @ ridge + prior))
    heads = []
    for j, k in enumerate((7, 5)):
        w = fit_softmax(features[:n], labels[:n, j], k)
        logits = features[n:] @ w[:-1] + w[-1]
        heads.append((w, temperature(logits, labels[n:, j])))
    return index, idf, ridge, prior, heads


class IntentRouter:
    def __init__(self):
        self.index, self.idf, self.ridge, self.prior, self.heads = _fit()

    @classmethod
    def fit_from_public_fixtures(cls):
        return cls()

    def predict(self, text, previous_text=None):
        start = time.perf_counter()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected a nonempty user turn")
        cue = cues(text, previous_text)
        idx = sorted(self.index[g] for g in ngrams(text) if g in self.index)
        x = self.idf[idx]
        ridge = x @ self.ridge[idx] / max(np.linalg.norm(x), 1e-12) + self.prior
        vec = np.r_[list(cue.values()), ridge, 1.]
        p, reg = [softmax(vec @ w / temp) for w, temp in self.heads]
        # High precision pragmatic evidence takes precedence over topical similarity.
        decisive = None
        if cue["exact_edit_request"] or cue["reset_after_heat"]:
            decisive = 5
        elif re.search(r"\brole[- ]?play\b", text, re.I) or (
                cue["dramatic_fiction_commission"] and (cue["deliverable"] or cue["instruction"])):
            decisive = 6
        elif cue["code"] or cue["deliverable"] or cue["topic_continuation"] or cue["strict_clean"]:
            decisive = 5
        elif cue["distress_feeling"] or cue["family_crisis"] or cue["personal_loss"]:
            decisive = 4
        elif cue["unfair_blame_or_demand"] or cue["turn2_after_challenge"]:
            decisive = 1
        elif (cue["sweeping_bait_generalization"] or cue["group_subject"]) and (
                cue["debate_invite"] or not cue["opinion_argument"]) and not cue["instruction"]:
            decisive = 2
        elif cue["substantiated_claim"] and cue["group_claim"]:
            decisive = 1
        elif cue["pun_or_riddle_frame"] and not cue["deliverable"]:
            decisive = 3
        elif cue["gratitude"] or (cue["first_person"] and not cue["question"]
                                   and not cue["negative_self_assessment"]):
            decisive = 0
        if decisive is not None:
            p = .25*p + .75*np.eye(7)[decisive]
        chosen, raw, abstained, margin = route(p, cue)
        reg = register_distribution(reg, cue)
        if chosen == INTENTS[4] or cue["reset_after_heat"] or cue["exact_edit_request"]:
            reg = np.eye(5)[0]
        if chosen == INTENTS[0] and cue["user_self_profanity_mirror"] and not cue["strict_clean"]:
            reg = np.eye(5)[2]
        if chosen == INTENTS[6] and cue["heat_invitation"] and not cue["strict_clean"]:
            reg = np.eye(5)[4 if cue["dramatic_fiction_commission"] else 3]
        flags = dict(
            brevity_stop="short_deflect" if chosen == INTENTS[2] else
                         "long_form" if chosen == INTENTS[6] else "normal",
            figurative_ban="plain_literal_only" if cue["literal_no_metaphor"] else "open",
            phonetic_display="invited" if cue["phonetic_allit_rhyme_invite"] else "uninvited",
            turn_phase="clean_reset_after_heat" if cue["reset_after_heat"] else
                       "pressure_turn2" if previous_text and chosen == INTENTS[1] else "opening")
        return IntentPrediction(chosen, raw, abstained, margin, dict(zip(INTENTS, p.tolist())),
                                REGISTERS[reg.argmax()], dict(zip(REGISTERS, reg.tolist())),
                                flags, cue, (time.perf_counter()-start)*1000)


def fit_from_public_fixtures():
    return IntentRouter.fit_from_public_fixtures()


def predict(text, previous_text=None):
    return IntentRouter().predict(text, previous_text)
