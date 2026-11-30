# importation
import os
os.environ["KERAS_BACKEND"] = "torch"  # Keras seul, sans TensorFlow (doit précéder l'import de keras)

import json
import random
import re
import string
import sys
import unicodedata
from pathlib import Path
from pprint import pprint

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from spellchecker import SpellChecker
from keras.layers import Dense, Dropout, Input
from keras.models import Sequential
from keras.optimizers import Adam

from ner import predict_entities  # DistilCamemBERT-NER fine-tuné (dossier ner_model/)


nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)

# 1. chargement du fichier json
json_path = Path(__file__).resolve().parent / "ia_chat_data (2).json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 2. affichage de toutes les intentions
for intent in data["intents"]:
    print(intent["intent"])

# 3. création des listes
classes = []            # a. intentions uniques
input_texts = []        # b. questions / patterns
output_intentions = []  # c. intention de chaque question
tokens = []             # d. tokens lemmatisés

lemmatizer = WordNetLemmatizer()


def normaliser(text):
    """l'IA -> l IA : sépare les élisions pour que 'IA' soit reconnu seul."""
    return text.replace("’", "'").replace("'", " ")
 
for intent in data["intents"]:
    if intent["intent"] not in classes:
        classes.append(intent["intent"])
 
    for question in intent["questions"]:
        input_texts.append(question)
        output_intentions.append(intent["intent"])
 
        # i. tokenization par mot
        for tok in nltk.word_tokenize(normaliser(question)):
            # ii. supprimer les tokens qui ne contiennent que des symboles
            if all(c in string.punctuation for c in tok):
                continue
            # iii. minuscules puis lemmatisation
            tokens.append(lemmatizer.lemmatize(tok.lower()))
 
print("\nclasses :", classes)
print("\ninput_texts :", input_texts)
print("\noutput_intentions :", output_intentions)
print("\ntokens :", tokens)
#tache II
vocab = sorted(set(tokens))
#creation
#Une List training qui contient les représentations numériques de chaque question/pattern X et les représentations numérique des intentions correspondantes Target
trainning = []
for text, intent_name in zip(input_texts, output_intentions):
    # mots (lemmatisés) de cette question
    words = []
    for tok in nltk.word_tokenize(normaliser(text)):
        if all(c in string.punctuation for c in tok):
            continue
        words.append(lemmatizer.lemmatize(tok.lower()))

    # i. One-Hot encoding de la question (sac de mots sur le vocabulaire)
    X = [1 if w in words else 0 for w in vocab]
    # One-Hot encoding de l'intention (Target)
    target = [0] * len(classes)
    target[classes.index(intent_name)] = 1

    trainning.append([X, target])

# b. mélanger les éléments de la liste
random.shuffle(trainning)

# c. convertir la liste en array
trainning = np.array(trainning, dtype=object)

# d. séparer train_x et train_y
train_x = np.array(list(trainning[:, 0]), dtype=np.float32)
train_y = np.array(list(trainning[:, 1]), dtype=np.float32)

print("\nvocab size :", len(vocab))
print("train_x shape :", train_x.shape)
print("train_y shape :", train_y.shape)

# tache III : réseau de neurones avec Keras
# 1. définition de quelques paramètres
input_shape = (len(train_x[0]),)   # taille du vocabulaire
output_shape = len(train_y[0])     # nombre d'intentions
epochs = 100
batch_size = 8

# 2. modèle Deep Learning
model = Sequential([
    Input(shape=input_shape),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(output_shape, activation="softmax"),
])

model.compile(
    loss="categorical_crossentropy",
    optimizer=Adam(learning_rate=0.001),
    metrics=["accuracy"],
)
model.summary()

# 3. entraînement du modèle
history = model.fit(
    train_x, train_y,
    epochs=epochs,
    batch_size=batch_size,
    verbose=1,
)

# tache IV : prédiction
def bag_of_words(text):
    words = [
        lemmatizer.lemmatize(tok.lower())
        for tok in nltk.word_tokenize(normaliser(text))
        if not all(c in string.punctuation for c in tok)
    ]
    return np.array([[1 if w in words else 0 for w in vocab]], dtype=np.float32)


# tache V : détection des entités (dictionnaire "entities" du JSON)
# {"entities": {"type": ["valeur1", "valeur2", ...]}} : à enrichir avec le corpus
entity_values = [
    (value, etype)
    for etype, values in data.get("entities", {}).items()
    for value in values
]
entity_values.sort(key=lambda ev: len(ev[0]), reverse=True)  # les plus longues d'abord


def detect_entities(text):
    text = text.replace("’", "'")
    found = []
    taken = []  # zones déjà prises, pour éviter les chevauchements
    # 1. modèle DistilCamemBERT fine-tuné (ner_train.py) : repère aussi des valeurs absentes des listes
    for value, etype, start, end in predict_entities(text):
        taken.append((start, end))
        found.append((value, etype))
    # 2. mots-clés du JSON en complément
    for value, etype in entity_values:
        pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.group(0), etype))
    # montants chiffrés : "500 €", "2000 euros", "300 dh"
    for m in re.finditer(r"\d+(?:[.,]\d+)?\s?(?:€|euros?|eur|dhs?|dirhams?|\$)(?!\w)", text, flags=re.IGNORECASE):
        if not any(m.start() < e and m.end() > s for s, e in taken):
            taken.append((m.start(), m.end()))
            found.append((m.group(0), "prix"))
    return found


# type de question (comment, pourquoi, qu'est-ce que...) : mots-clés du JSON "question_types"
question_patterns = [
    (kw, qtype)
    for qtype, kws in data.get("question_types", {}).items()
    for kw in kws
]


def detect_question_type(text):
    """Retourne le type dont le mot-clé apparaît en premier dans la phrase (None sinon)."""
    t = text.replace("’", "'")
    best = None  # (position, -longueur, type)
    for kw, qtype in question_patterns:
        m = re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", t, flags=re.IGNORECASE)
        if m:
            cand = (m.start(), -len(kw), qtype)
            if best is None or cand < best:
                best = cand
    return best[2] if best else None


SEUIL = 0.7  # score minimal pour accepter une prédiction


def predict_intent(text):
    bow = bag_of_words(text)
    # aucun mot connu du vocabulaire : le modèle n'a rien à analyser
    if bow.sum() == 0:
        return None, 0.0
    probs = model.predict(bow, verbose=0)[0]
    idx = int(np.argmax(probs))
    if probs[idx] < SEUIL:
        return None, float(probs[idx])
    return classes[idx], float(probs[idx])


# tache VI : état de la conversation (State.md), mis à jour après chaque message
STATE_PATH = Path(__file__).resolve().parent / "State.md"
IGNORER = {"salutation", "Au revoir", "Remerciement"}  # intentions qui ne mettent pas l'état à jour

# slots affichés dans State.md (dans cet ordre) : "intention", "type_question", le profil d'orientation
# (domaine, niveau, recommandation) puis les types d'entités
SLOTS = ["intention", "type_question", "domaine", "niveau", "recommandation"] + list(data.get("entities", {}).keys())
state = {slot: None for slot in SLOTS}
historique = []


def update_state(question, intention, qtype, entities):
    if intention in IGNORER:
        return False
    if intention is not None:  # intention inconnue : on garde la précédente
        state["intention"] = intention
        if qtype:
            state["type_question"] = qtype
    for value, etype in entities:  # la valeur la plus récente remplace l'ancienne
        state[etype] = value
    historique.append((question, intention or "inconnue"))
    return True


def write_state():
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        f.write("# État du chatbot\n\n")
        f.write("| Slot | Valeur |\n|---|---|\n")
        for slot in SLOTS:
            f.write(f"| {slot} | {state[slot] if state[slot] else '—'} |\n")
        f.write("\n## Historique\n")
        for i, (q, it) in enumerate(historique, 1):
            f.write(f"{i}. {q} → *{it}*\n")


write_state()  # crée State.md dès le démarrage (état vide)

# tache VII : conseiller d'orientation
# Le bot répond (réponses du JSON), collecte le profil de l'utilisateur (domaine, niveau, entités)
# au fil des messages et recommande des filières du catalogue "filieres" du JSON.
# python tache1.py --debug : affiche aussi type de question, entités, scores par classe et state
DEBUG = "--debug" in sys.argv

CATALOGUE = data.get("filieres", [])
REPONSES = {it["intent"]: it["responses"] for it in data["intents"]}
NIVEAUX = ["debutant", "bases", "avance"]  # du plus faible au plus fort
LIBELLE_NIVEAU = {"debutant": "débutant", "bases": "avec des bases", "avance": "confirmé"}
LIBELLE_DOMAINE = {
    "ia": "l'intelligence artificielle",
    "cybersecurite": "la cybersécurité",
    "bureautique": "la bureautique certifiée (Microsoft Office)",
}

# mots-clés (hors entités) qui indiquent un domaine d'intérêt ou un niveau dans une phrase
MOTS_DOMAINE = {
    "ia": ["ia", "intelligence artificielle", "machine learning", "deep learning", "data", "données", "algorithme"],
    "cybersecurite": ["cybersécurité", "cybersecurite", "cyber", "hacking", "hacker", "forensique", "sécurité informatique", "menace", "menaces"],
    "bureautique": ["bureautique", "bureauticien", "microsoft office", "office", "tableur", "traitement de texte", "secrétariat", "administration"],
}
MOTS_NIVEAU = {  # testés dans cet ordre : "sans expérience" doit passer avant "expérience"
    "debutant": ["débutant", "debutant", "débute", "novice", "zéro", "zero", "jamais", "aucune expérience", "sans expérience",
                 "aucune notion", "aucune connaissance", "ne connais rien", "ne connais pas", "pas du tout"],
    "avance": ["confirmé", "confirme", "avancé", "avance", "expert", "expérimenté", "plusieurs années"],
    "bases": ["bases", "déjà", "connais", "connaissance", "connaissances", "un peu de", "un peut de", "un peu d'", "un peut d'",
              "quelques notions", "expérience", "notions"],
}

QUESTION_DOMAINE = ("Pour bien vous orienter, qu'est-ce qui vous attire le plus : l'intelligence artificielle, "
                    "la cybersécurité ou la bureautique certifiée (Word, Excel...) ?")
QUESTION_NIVEAU = {
    "ia": "Avez-vous déjà des bases en programmation (Python, SQL...) ou partez-vous de zéro ?",
    "cybersecurite": "Avez-vous déjà des notions en sécurité informatique, ou êtes-vous débutant ?",
}
QUESTION_LOGICIEL = ("Quel logiciel vous intéresse en priorité : Word, Excel, Access, Outlook, PowerPoint ? "
                     "Ou plutôt le parcours complet de Bureauticien Certifié ?")


def sans_accents(texte):
    return "".join(c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn")


def contient(text, mots):
    """Un des mots apparaît dans le texte (mots entiers, accents et casse ignorés)."""
    t = sans_accents(text.lower().replace("’", "'"))
    return any(re.search(r"(?<!\w)" + re.escape(sans_accents(m)) + r"(?!\w)", t) for m in mots)


# correction des fautes de frappe (pyspellchecker) : les mots du chatbot sont protégés et prioritaires
MOTS_META = ["domaine", "domaines", "choix", "options", "possibilités", "filière", "filières", "orientation"]
spell = SpellChecker(language="fr")
_sources = [q for it in data["intents"] for q in it["questions"]]
_sources += [v for vals in data.get("entities", {}).values() for v in vals]
_sources += [m for mots in MOTS_DOMAINE.values() for m in mots] + MOTS_META
_sources += [t for f in CATALOGUE for t in f["declencheurs"] + [f["nom"]]]
mots_corpus = set()
for _src in _sources:
    mots_corpus.update(re.findall(r"[^\W\d_]+", _src.lower()))
spell.word_frequency.load_words(mots_corpus)


def corriger_mot(m):
    # mots très courts : trop ambigus ("xyz" ne doit pas devenir "bye")
    if len(m) <= 3 or not m.isalpha() or m in spell:
        return m
    # une faute de frappe garde presque toujours la 1re lettre : sinon on laisse le mot tel quel
    candidats = {c for c in (spell.candidates(m) or ()) if c[0] == m[0]}
    if not candidats:
        return m
    # lettres inversées (qoui -> quoi) d'abord, puis mot du chatbot, même longueur, fréquence en français
    return max(candidats, key=lambda c: (sorted(c) == sorted(m), c in mots_corpus, len(c) == len(m),
                                         spell.word_usage_frequency(c)))


def corriger(texte):
    """Ne remplace que les mots fautifs : ponctuation et espaces restent intacts."""
    texte = texte.replace("’", "'").lower()
    return re.sub(r"[^\W\d_]+", lambda mo: corriger_mot(mo.group(0)), texte)


def cle(valeur):
    """Forme comparable d'une valeur : minuscules, sans 's' final (Pandas = panda)."""
    return valeur.lower().rstrip("s")


CASSE = {v.lower(): v for v, _ in entity_values}
LIBELLE_SLOT = {"domaine_ia": "thème", "metier": "métier", "modalite": "modalité", "etablissement": "établissement",
                "prix": "budget"}  # les autres slots gardent leur nom (langage, framework, logiciel...)
mentionnes = set()  # toutes les valeurs d'entités citées pendant la conversation (state ne garde que la dernière)
demandes = {"domaine": 0, "niveau": 0, "logiciel": 0}  # combien de fois chaque question a été posée
domaine_explicite = False  # True si l'utilisateur a nommé son domaine (sinon on le déduit des entités)
derniere_reco = None
derniere_question = None
derniere_attente = None  # slot de la dernière question posée (domaine, niveau, logiciel)
ambigus = []  # domaines cités ensemble dans la dernière phrase (l'utilisateur doit choisir)
incompris = 0  # messages incompris d'affilée


def deduire_domaine():
    """Domaine dont les filières ont le plus de déclencheurs parmi les valeurs citées (None si égalité/aucun)."""
    scores = {d: 0 for d in LIBELLE_DOMAINE}
    for f in CATALOGUE:
        scores[f["domaine"]] += sum(cle(t) in mentionnes for t in f["declencheurs"])
    meilleur = max(scores.values())
    tops = [d for d, s in scores.items() if s == meilleur]
    return tops[0] if meilleur > 0 and len(tops) == 1 else None


def maj_profil(text, entities):
    """Met à jour domaine, niveau et valeurs citées. Retourne la liste des informations nouvelles."""
    global domaine_explicite, ambigus
    nouveau = []
    for value, etype in entities:
        value = CASSE.get(value.lower(), value)  # orthographe du JSON (Python, IA) même si le texte est en minuscules
        if cle(value) not in mentionnes:
            nouveau.append(f"{LIBELLE_SLOT.get(etype, etype)} : {value}")
        mentionnes.add(cle(value))
        state[etype] = value
    # domaine : nommé explicitement (un seul domaine dans la phrase), sinon déduit des entités
    trouves = [d for d, mots in MOTS_DOMAINE.items() if contient(text, mots)]
    ambigus = trouves if len(trouves) > 1 else []
    if len(trouves) == 1:
        if state["domaine"] != trouves[0]:
            nouveau.append(f"domaine : {LIBELLE_DOMAINE[trouves[0]]}")
            if state["domaine"] is not None:  # nouveau domaine : on redemande le niveau (bases en Python != bases en cyber)
                state["niveau"] = None
                demandes["niveau"] = 0
        state["domaine"] = trouves[0]
        domaine_explicite = True
    elif not domaine_explicite:
        deduit = deduire_domaine()
        if deduit and deduit != state["domaine"]:
            nouveau.append(f"domaine : {LIBELLE_DOMAINE[deduit]} (déduit)")
            state["domaine"] = deduit
    for niveau in ("debutant", "avance", "bases"):
        if contient(text, MOTS_NIVEAU[niveau]):
            if state["niveau"] != niveau:
                nouveau.append(f"niveau : {LIBELLE_NIVEAU[niveau]}")
            state["niveau"] = niveau
            break
    # réponse brève à la question de niveau : "un peu", "pas mal", "moyen"
    if state["niveau"] is None and derniere_attente == "niveau" and contient(text, ["un peu", "un peut", "pas mal", "moyen"]):
        state["niveau"] = "bases"
        nouveau.append(f"niveau : {LIBELLE_NIVEAU['bases']}")
    # réponse à la question de niveau en citant un langage/framework ("je connais Python") : il a des bases
    if state["niveau"] is None and derniere_attente == "niveau" and any(et in ("langage", "framework") for _, et in entities):
        state["niveau"] = "bases"
        nouveau.append(f"niveau : {LIBELLE_NIVEAU['bases']} (déduit)")
    return nouveau


def score_filiere(f):
    # déclencheurs cités (pondérés : un déclencheur unique pèse plus qu'un parmi dix) + proximité du niveau
    s = 4 * sum(cle(t) in mentionnes for t in f["declencheurs"]) / len(f["declencheurs"])
    if state["niveau"]:
        ecart = abs(NIVEAUX.index(f["niveau"]) - NIVEAUX.index(state["niveau"]))
        s += {0: 3, 1: 1}.get(ecart, 0)
    return s


def pourquoi(f):
    raisons = []
    cites = [t for t in f["declencheurs"] if cle(t) in mentionnes]
    if cites:
        raisons.append("vous avez cité " + ", ".join(cites))
    if state["niveau"] == f["niveau"]:
        raisons.append(f"adapté à un profil {LIBELLE_NIVEAU[f['niveau']]}")
    return " ; ".join(raisons) or "correspond à votre domaine"


def recommander(n=2):
    candidats = [f for f in CATALOGUE if f["domaine"] == state["domaine"]]
    return sorted(candidats, key=score_filiere, reverse=True)[:n]  # tri stable : ordre du catalogue si égalité


def texte_reco(recs):
    lignes = [f"D'après votre profil, voici ce que je vous recommande dans le domaine de {LIBELLE_DOMAINE[state['domaine']]} :"]
    for i, f in enumerate(recs, 1):
        lignes.append(f"  {i}. {f['nom']} ({f['details']})")
        lignes.append(f"     Débouchés : {f['debouches']}.")
        lignes.append(f"     Pourquoi : {pourquoi(f)}.")
    lignes.append("Souhaitez-vous des précisions sur l'une d'elles, ou explorer un autre domaine ?")
    return "\n".join(lignes)


def apercu_domaines():
    return ("Je peux vous orienter dans trois domaines : " + " ; ".join(LIBELLE_DOMAINE.values()) +
            ". Parlez-moi de ce qui vous plaît (maths, code, sécurité, logiciels de bureau...) et je vous guiderai.")


def prochaine_etape():
    """Question à poser ou recommandation à donner, selon ce que l'on sait déjà (None : rien à ajouter)."""
    global derniere_reco, derniere_question, derniere_attente
    d = state["domaine"]
    question = None
    if d is None:
        if ambigus:
            derniere_attente = "domaine"
            question = ("Vous avez cité plusieurs domaines (" + ", ".join(LIBELLE_DOMAINE[a] for a in ambigus) +
                        "). Lequel vous attire le plus en priorité ?")
        elif demandes["domaine"] >= 2:
            return apercu_domaines()
        else:
            demandes["domaine"] += 1
            derniere_attente = "domaine"
            question = QUESTION_DOMAINE
    elif d == "bureautique":
        if not state["logiciel"] and demandes["logiciel"] < 1:
            demandes["logiciel"] += 1
            derniere_attente = "logiciel"
            question = QUESTION_LOGICIEL
    elif state["niveau"] is None and demandes["niveau"] < 1:
        demandes["niveau"] += 1
        derniere_attente = "niveau"
        question = QUESTION_NIVEAU[d]
    if question:
        derniere_question = question
        return question
    # profil suffisant : on recommande, sans répéter la même recommandation
    recs = recommander()
    noms = " ; ".join(f["nom"] for f in recs)
    signature = (state["domaine"], state["niveau"], noms)
    if signature == derniere_reco:
        return None
    derniere_reco = signature
    state["recommandation"] = noms
    derniere_question = None
    derniere_attente = None
    return texte_reco(recs)


def repondre(question, intention, qtype, entities):
    """Retourne (texte du bot, conversation terminée ?)."""
    global incompris
    nouveau = maj_profil(question, entities)
    # simple réponse à notre question ("l'IA", "je pars de zéro") et non une question : on ne récite pas le cours
    if intention not in ("salutation", "Au revoir", "Remerciement") and derniere_question and nouveau and qtype is None:
        intention = None
    reponse = random.choice(REPONSES[intention]) if intention else None
    if intention == "Au revoir":
        recap = f" Pour rappel, ma recommandation : {state['recommandation']}." if state["recommandation"] else ""
        return reponse + recap, True
    if intention == "Remerciement":
        return reponse, False
    parties = []
    if intention == "salutation":
        parties.append(reponse.rstrip().rstrip("!.?") + ". Je suis votre conseiller d'orientation : je vais mieux vous connaître pour vous recommander une filière.")
        if nouveau:
            parties.append("J'ai noté : " + ", ".join(nouveau) + ".")
    elif intention is None and not nouveau and contient(question, MOTS_META[:5]):
        parties.append(apercu_domaines())  # "quels sont les domaines ?", "quels choix ai-je ?"
    elif intention:
        parties.append(reponse)
        if nouveau:
            parties.append("J'ai noté : " + ", ".join(nouveau) + ".")
    elif nouveau:  # pas d'intention reconnue, mais l'utilisateur répond à nos questions
        parties.append("Merci, j'ai noté : " + ", ".join(nouveau) + ".")
    else:
        incompris += 1
        parties.append("Je n'ai pas bien compris, mais je suis là pour vous orienter vers la bonne filière.")
        if state["domaine"] is None and incompris >= 2:
            parties.append(apercu_domaines())
        elif derniere_question:
            parties.append(derniere_question)
        else:
            parties.append("Vous pouvez me demander des précisions sur ces filières, ou me parler d'un autre domaine.")
        return " ".join(parties), False
    incompris = 0
    suite = prochaine_etape()
    if suite:
        parties.append(suite)
    return "\n".join(parties), False


print("\n--- Conseiller d'orientation (tapez 'quit' pour arrêter) ---")
demandes["domaine"] = 1
derniere_question = QUESTION_DOMAINE
print("Bot : Bonjour ! Je suis votre conseiller d'orientation. Je vais vous poser quelques questions "
      "pour vous recommander la filière qui vous correspond.\n" + QUESTION_DOMAINE)
while True:
    try:
        question = input("Vous : ").strip()
    except EOFError:
        break
    if question.lower() in ("quit", "exit", "q"):
        break
    if not question:
        continue
    compris = corriger(question)
    if compris != question.replace("’", "'").lower():
        print(f"  (j'ai compris : « {compris} »)")
    question = compris
    qtype = detect_question_type(question)
    entities = detect_entities(question)
    intention, score = predict_intent(question)
    if DEBUG:
        if qtype:
            print("  Type de question :", qtype)
        if entities:
            print("  Entités :", ", ".join(f"{v} ({t})" for v, t in entities))
        if bag_of_words(question).sum() > 0:
            probs = model.predict(bag_of_words(question), verbose=0)[0]
            for i in np.argsort(probs)[::-1]:  # du score le plus élevé au plus bas
                print(f"  Classe {i} | {classes[i]:<30} | {probs[i]:.2%}")
        if intention is None:
            print(f"  Intention : inconnue | Score : {score:.2%}")
        else:
            print(f"  Intention : {intention} | Classe : {classes.index(intention)} | Score : {score:.2%}")
    texte, fin = repondre(question, intention, qtype, entities)
    update_state(question, intention, qtype, entities)
    write_state()
    print("Bot :", texte)
    if DEBUG:
        print("  state =", end=" ")
        pprint(state, sort_dicts=False)
    if fin:
        break
