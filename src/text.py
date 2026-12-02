import re
STOP = set("""a an the of to in on for and or is are was were be been it its this that these those with as at by from how what when where which who whom do does did
can could should would will my i me we you your our their they them if not no than then so such any all per into about after before within get take pay much many long often
someone there here has have had am out up off over under again further once each other some only own same too very just also""".split())


def stem(w):
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def terms(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP and len(w) > 1]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text)) if len(s.strip()) > 3]
