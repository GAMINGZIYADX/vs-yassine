# Converti depuis tp_chatbot_classificateur_intention_1.ipynb (cellules séparées par '# %%')

# %%
#Charger les données du fichier Json dans une variable de type dictionnaire.
import json
from pathlib import Path
with open(Path(__file__).resolve().parent / 'intents_chatbot_orientation.json', 'r', encoding='UTF-8') as file:
    data = json.load(file)
print(json.dumps(data, indent=2, ensure_ascii=False))

# %%
# Afficher toutes les intentions dans le dictionnaire.

for intent in data["intents"]:
  print(intent['tag'])

# %%
#Une List qui contient toutes les questions/patterns ==> input_texts.
input_texts=[]
for intent in data['intents']:
  for question in intent['patterns']:
    input_texts.append(question)
print(input_texts)
print(len(input_texts))

# %%
#Une List qui contient toutes les intentions (uniques) ==> classes
classes=[]
for intent in data['intents']:
  classes.append(intent['tag'])
print(classes)

# %%
#Une List qui contient l’intention correspondante pour chaque questions/patterns
output_intentions=[]
for intent in data['intents']:
  for question in intent['patterns']:

    output_intentions.append(intent['tag'])

print(output_intentions)
print(len(output_intentions))

# %%
#pip install spacy
#python -m spacy download fr_core_news_sm

# %%
#Appliquer la tokenization par mot et la lemmatisation francais
import spacy

# Charger le modèle français
nlp = spacy.load("fr_core_news_sm")

list_tockens=[]
for intent in data['intents']:
  for question in intent['patterns']:
    # Analyser le texte
    doc = nlp(question.lower())
    for token in doc:
      list_tockens.append(token.lemma_)

print(list_tockens)
print(f"size tokens : {len(list_tockens)}")

# %%
#Supprimer les tokens qui contient seulement les symboles.
import string
list_tockens = [t for t in list_tockens if t not in string.punctuation]
print(list_tockens)

# %%
print(len(list_tockens))

# %%
# laisser seulement les valeurs uniques dans la liste list_tockens
list_tockens = list(dict.fromkeys(list_tockens))

print(list_tockens)

# %%
print(len(list_tockens))

# %%
'''
Une List training qui contient les représentations numériques de chaque
question/pattern X et les représentations numérique des intentions
correspondantes Target. Exemple :
Training = [ [ [X1] , [Target1] ],
 [ [X2] , [Target2] ],
 [ [X3] , [Target3] ],
 [ [X4] , [Target4] ],
 [ [X5] , [Target5] ],
 ... ]
'''
training = []
for phrase in input_texts :
  vect_x=[0 for i in range(len(list_tockens))]
  tok = nlp(phrase.lower())

  vect_y=[0 for i in range(len(classes))]
  idx=input_texts.index(phrase)
  intent=output_intentions[idx]
  idx=classes.index(intent )
  vect_y[idx]=1
  #print(vect_y)

 # print(t)
  for item in tok:
        result=item.lemma_
        if result not in string.punctuation:
            if result in list_tockens:
                idx=list_tockens.index(result)
                #print(idx)
                vect_x[idx]=1
  training.append([vect_x, vect_y])

  #print(vect_x)
  #print(len(input_texts))
print(training)
print(len(training))

# %%
print(training[100])
print(input_texts[100])
print(list_tockens)
print(classes)
print(output_intentions[100])

# %%
'''
Mélanger les éléments de la List Training en utilisant :
random.shuffle(training)
'''
import random
import numpy as np

print(len(training))
# mélanger les données et les convertir en array
random.shuffle(training)
'''
Convertir la list Training en Array.

'''
training = np.array(training, dtype=object)
print(training)

# %%
# séparer les features et les labels target
train_X = np.array(list(training[:, 0]))
train_y = np.array(list(training[:, 1]))

# %%
print(train_X.shape, train_y.shape)

# %% [markdown]
# Taches3 : appliquer un modèle Réseau de neurones sur les données d’entrainement en
# utilisant Tensorflow\Keras.
# 1. Définition de quelques paramètres :
# 2. Modèle Deep Learning
# 3. Entraînement du modèle

# %%
input_size = (len(train_X[0]),)
output_shape = len(train_y[0])
epochs = 10

# %%
import os
os.environ.setdefault("KERAS_BACKEND", "torch")  # Keras seul, sans TensorFlow
import keras
from keras import Sequential
from keras.layers import Dense, Input

# %%
model = Sequential()
model.add(Input(shape=input_size))
model.add(Dense(128, activation="relu"))
model.add(Dense(64,  activation="relu"))
model.add(Dense(output_shape,  activation="softmax"))

ada = keras.optimizers.Adam(learning_rate=0.01)
model.compile(loss='categorical_crossentropy', optimizer=ada, metrics=['accuracy'])

# %%
print(model.summary())

# %%
model.fit(x=train_X, y=train_y, epochs=epochs, verbose=1 )

# %%
model.save("mychatbotmodel_v001.h5")

# %%
from spellchecker import SpellChecker

spell = SpellChecker(language='fr')
def corriger_texte(text_user):

    mots = text_user.split()
    mots_corriges = []

    for mot in mots:
        correction = spell.correction(mot)
        mots_corriges.append(correction)

    return " ".join(mots_corriges)

# %%

# fonction qui permet de convertir le texte saisi par l'utilisateur en representation numérique
def input_representation(user_text):
  vect_x=[0 for i in range(len(list_tockens))]
  tok = nlp(user_text.lower())
  for item in tok:
        result=item.lemma_
        print(result)
        if result not in string.punctuation:
            if result in list_tockens:
                idx=list_tockens.index(result)
                vect_x[idx]=1
  return vect_x

# %%
import pandas as pd

text_user = input("saisir votre texte : ")
# predire l'intention avec le model
predictions = model.predict(np.array([input_representation(text_user)]))
# afficher les scores de toutes les classes en pourcentage
# Trier les indices par ordre décroissant
indices = np.argsort(predictions[0])[::-1]
score_max = predictions[0][indices[0]]*100
print(f"score max : {score_max}")
class_max = classes[indices[0]]
print(f"class max : {class_max}")
# Afficher les classes avec leurs scores
# Créer le DataFrame
df = pd.DataFrame({
    "Intention": [classes[i] for i in indices],
    "Score": [predictions[0][i]*100 for i in indices]
})

print(df)

# %%
# import pandas as pd
# import numpy as np
# # ===== NOUVEAU : Sentence Transformers =====
# from sentence_transformers import SentenceTransformer, util

# # ===== NOUVEAU : paramètres configurables =====
# MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
# SEUIL_SIMILARITE = 0.55   # en dessous de ce score : "je n'ai pas compris"

# # ===== NOUVEAU : chargement du modèle + embeddings des exemples =====
# # Le "if" garantit que ce calcul se fait UNE SEULE FOIS (pas à chaque question).
# if "st_model" not in globals():
#     st_model = SentenceTransformer(MODEL_NAME)
#     # embeddings des 280 patterns (normalisés : produit scalaire = similarité cosinus)
#     pattern_embeddings = st_model.encode(
#         input_texts, convert_to_tensor=True, normalize_embeddings=True
#     )
#     # positions des patterns de chaque intention (pour prendre le meilleur score par intention)
#     idx_par_classe = {
#         c: [j for j, t in enumerate(output_intentions) if t == c] for c in classes
#     }

# text_user = input("saisir votre texte : ")

# # ===== NOUVEAU : remplace model.predict(...) =====
# # 1) embedding de la question de l'utilisateur
# emb_user = st_model.encode(text_user, convert_to_tensor=True, normalize_embeddings=True)
# # 2) similarité cosinus avec les 280 exemples
# sims = util.cos_sim(emb_user, pattern_embeddings)[0].cpu().numpy()
# # 3) score de chaque intention = similarité de son exemple le plus proche
# predictions = np.array([[sims[idx_par_classe[c]].max() for c in classes]])

# # afficher les scores de toutes les classes en pourcentage
# # Trier les indices par ordre décroissant
# indices = np.argsort(predictions[0])[::-1]
# score_max = predictions[0][indices[0]]*100
# print(f"score max : {score_max}")
# class_max = classes[indices[0]]
# print(f"class max : {class_max}")

# # ===== NOUVEAU : seuil de similarité =====
# # Si le score est trop faible, ou si l'exemple le plus proche est hors-sujet ("inconnu"),
# # le chatbot dit qu'il n'a pas compris (réponse prise dans le JSON).
# if predictions[0][indices[0]] < SEUIL_SIMILARITE or class_max == "inconnu":
#     reponse_inconnu = [i for i in data["intents"] if i["tag"] == "inconnu"][0]["responses"][0]
#     print("Intention retenue : inconnu")
#     print(reponse_inconnu)
# else:
#     print(f"Intention retenue : {class_max}")

# # ===== NOUVEAU : exemple du JSON le plus proche de la phrase =====
# print("Exemple le plus proche :", input_texts[int(sims.argmax())])

# # Afficher les classes avec leurs scores
# # Créer le DataFrame
# df = pd.DataFrame({
#     "Intention": [classes[i] for i in indices],
#     "Score": [predictions[0][i]*100 for i in indices]
# })

# df

# %%
# %pip uninstall -y spellchecker pyspellchecker
# %pip install pyspellchecker

# %%
import re
import pandas as pd
import numpy as np
# ===== NOUVEAU : PySpellChecker (correction orthographique) =====
from spellchecker import SpellChecker

# ===== NOUVEAU : paramètre configurable =====
SEUIL_CONFIANCE = 0.60   # en dessous de ce score (60 %) : "je n'ai pas compris"

# ===== NOUVEAU : chargement unique du correcteur =====
spell = SpellChecker(language="fr")
# On ajoute au dictionnaire tous les mots du JSON (python, pandas, cybersécurité,
# salam, sbah...) pour que le correcteur ne les "corrige" pas à tort.
spell.word_frequency.load_words(
    {w for t in input_texts for w in re.findall(r"\w+", t.lower())}
)

# ===== NOUVEAU : fonction de correction orthographique =====


text_user = input("saisir votre texte : ")

# ===== NOUVEAU : on corrige la phrase avant de la donner au modèle =====
text_corrige = corriger_texte(text_user)
print(f"texte corrigé : {text_corrige}")

# predire l'intention avec le model  (code d'origine, mais avec le texte corrigé)
predictions = model.predict(np.array([input_representation(text_corrige)]))
# afficher les scores de toutes les classes en pourcentage
# Trier les indices par ordre décroissant
indices = np.argsort(predictions[0])[::-1]
score_max = predictions[0][indices[0]]*100
print(f"score max : {score_max}")
class_max = classes[indices[0]]
print(f"class max : {class_max}")

# ===== NOUVEAU : seuil de confiance =====
if predictions[0][indices[0]] < SEUIL_CONFIANCE or class_max == "inconnu":
    reponse_inconnu = [i for i in data["intents"] if i["tag"] == "inconnu"][0]["responses"][0]
    print("Intention retenue : inconnu")
    print(reponse_inconnu)
else:
    print(f"Intention retenue : {class_max}")

# Afficher les classes avec leurs scores
# Créer le DataFrame
df = pd.DataFrame({
    "Intention": [classes[i] for i in indices],
    "Score": [f"{predictions[0][i] * 100:.2f}%" for i in indices]
})

print(df)

# %%
# %pip install transformers torch
# %pip install sacremoses

# %%


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "flaubert/flaubert_base_cased"
)

salutations = [
    "bonjour", "salut", "bonsoir", "coucou", "hello",
    "salam alaykoum", "sbah lkhir", "chatbot",
]

# %%
# token par mot sans lematization
word_tockens = []
for f in salutations:
    m = f.split()
    for piece in m:
        word_tockens.append(piece.lower())
word_tockens = list(dict.fromkeys(word_tockens))
print(word_tockens)

# %%
# récupérer le mot correcte si l'utilisateur commit une faute de frappe
# en utilisant BPE (Byte Pair Encoding (BPE)) Tokenizer pour détecter le mot incorrecte
# utiliser calcul de similarité pour trouver le mot proche dans la liste des messages word_tokens
import re
from difflib import get_close_matches
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("camembert-base")

phrases = [
    "salaau je ne sais pas la filière à postuler",
    "Je veut connaitre les poles disponible",
    "je veu une ormaton",
    "comant savoir la filières inteligence artificiel",
    "L'inteligence artificielle facilite l'apprentissage"
]

# vocab = list(tokenizer.get_vocab().keys())

def correcte(phrase):
    mots = phrase.split()

    for mot in mots:
        tokens = tokenizer.tokenize(mot)

        if len(tokens) > 1:
            print("=== BPE Tokenizer ===>", mot, ":", tokens)

            resultat = get_close_matches(
                mot, list_tockens, n=1, cutoff=0.5
            )

            if resultat:
                print("Mot probable :", resultat[0])
            else:
                print("Aucun mot correspondant")

for phrase in phrases:
    print(phrase)
    correcte(phrase)
    print("--------------------------------")

# %% [markdown]
# # NER

# %%
# %pip install transformers torch

# %%
# %pip install --upgrade gliner

# %%
from gliner import GLiNER

ner_model = GLiNER.from_pretrained("VAGOsolutions/SauerkrautLM-GLiNER")

# %%
labels = [
    "personne",
    "ville",
    "établissement de formation",
    "filière de formation",
    "diplôme",
    "métier",
]

def extraire_entites(texte, seuil=0.3):
    entities = ner_model.predict_entities(texte, labels, threshold=seuil)
    return [
        {"texte": e["text"], "label": e["label"], "score": round(e["score"], 3)}
        for e in entities
    ]

texte = input("saisir votre texte : ")

for ent in extraire_entites(texte):
    print(ent["texte"], "=>", ent["label"], "Score:", ent["score"])

# %%
labels = [
    "personne",
    "ville",
    "établissement de formation",
    "filière de formation",
    "diplôme",
    "métier",
]

# 1. Dictionnaire State
state = {
    "personne": None,
    "ville": None,
    "établissement de formation": None,
    "filière de formation": None,
    "diplôme": None,
    "métier": [],
    "intent_actuel": None
}

def mettre_a_jour_state(texte, state, seuil=0.3):
    entities = ner_model.predict_entities(texte, labels, threshold=seuil)
    
    for e in entities:
        lbl = e["label"]
        val = e["text"]
        
        if lbl in state:
            if isinstance(state[lbl], list):
                if val not in state[lbl]:
                    state[lbl].append(val)
            else:
                state[lbl] = val
                
    return state

def obtenir_champs_manquants(state):
    return [k for k, v in state.items() if not v and k != "intent_actuel"]

# --- Test de la conversation ---
while True:
    texte = input("Utilisateur (Type 'exit' to quit) : ")
    if texte.lower() == "exit":
        break
        
    state = mettre_a_jour_state(texte, state)
    champs_manquants = obtenir_champs_manquants(state)
    
    print("State mis à jour :", state)
    if champs_manquants:
        print("Champs manquants :", champs_manquants)
    else:
        print("État complet, Merci pour votre temps.")
    print("-" * 50)

# %%
states = {
    "intentions":None,
    "interets":[],
    "competences":[],
    "metiers":[],
    "outils":[],
    "niveau":[]
    }

# %%
def extraire_entites(texte, states):
    labels = [
        "interets",
        "competences",
        "metiers",
        "outils",
        "niveau"
    ]
    entities = ner_model.predict_entities(texte, labels, threshold=0.3)
    for e in entities:
        print(f"Entité extraite : {e['text']} => {e['label']} (Score: {round(e['score'], 3)})")
        states[e["label"]].append(e["text"])

# %%
extraire_entites(texte='Bonjour , je maitrise pandas, power BI, tensorflow', states=states)

# %%
print(states)

# %%
def extraire_entitions(txt):
    text_corrige = corriger_texte(txt)
    print(f"texte corrigé : {text_corrige}")

    # predire l'intention avec le model  (code d'origine, mais avec le texte corrigé)
    predictions = model.predict(np.array([input_representation(text_corrige)]))
    # afficher les scores de toutes les classes en pourcentage
    # Trier les indices par ordre décroissant
    indices = np.argsort(predictions[0])[::-1]
    score_max = predictions[0][indices[0]]*100
    print(f"score max : {score_max}")
    class_max = classes[indices[0]]
    #print(f"class max : {class_max}")
    return class_max, score_max


def get_response(tag):
    # """Kat-qleb f JSON 3la l'intent li tag dyalo = tag, w kat-rje3 réponse dyalo."""
        for intent in data["intents"]:
            if intent["tag"] == tag:
                return random.choice(intent["responses"])
        return get_response("inconnu")

# %%
reponse_inconnu = [i for i in data["intents"] if i["tag"] == "inconnu"][0]["responses"][0]


def gestionnaire_dialogue(msg,states):
    extraire_entites(texte=msg, states=states)
    intention, score = extraire_entitions(msg)
    if score < 50:  # score_max est en pourcentage
        return "j'ai pas compris"
    elif intention == "au_revoir":
        return "au revoir"
    elif intention == "recommencer":
        states.update({  # remise à zéro sur place (une réaffectation locale ne changerait pas le dict de l'appelant)
            "intentions":None,
            "interets":[],
            "competences":[],
            "metiers":[],
            "outils":[],
            "niveau":[]
        })
        return "d'acord"
    elif intention == "inconnu":
        return reponse_inconnu
    elif intention == "salutation":
        return get_response(salutation)
    elif intention == "presentation_pole":
        return get_response(presentation_pole)
    elif intention == "liste_filieres":
        return get_response(liste_filieres)
    elif intention == "orientation":
        return get_response(orientation)
    elif intention == "interets":
        return get_response(interets)
    elif intention == "competences":
        return get_response(competences)
    elif intention == "programme_formation":
        return get_response(programme_formation)
    elif intention == "metiers":
        return get_response(metiers)
    elif intention == "debouches":
        return get_response(debouches)
    elif intention == "conseils":
        return get_response(conseils)
    elif intention == "reformulation":
        return get_response(reformulation)
    else:
        return get_response("inconnu")

    return reponse_inconnu
