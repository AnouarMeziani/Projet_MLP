# Projet MLP : détection de faux billets de banque

Perceptron multicouche (MLP) **codé à la main avec NumPy** pour dire si un billet de banque est **authentique** ou **contrefait**, puis comparé au `MLPClassifier` de scikit-learn.

Projet de programmation, Licence 3 ISEI, Université Paris 8 (2026/2027)
Binôme : **Anouar Seif eddine Meziani** et **Yacine Belabed**

---

## Sommaire

1. [Le problème](#1-le-problème)
2. [Contenu du dépôt](#2-contenu-du-dépôt)
3. [Installation et lancement](#3-installation-et-lancement)
4. [Comment le projet est réalisé, étape par étape](#4-comment-le-projet-est-réalisé-étape-par-étape)
5. [Résultats](#5-résultats)
6. [Limites](#6-limites)

---

## 1. Le problème

On utilise la base **Banknote Authentication** du dépôt UCI. Chaque ligne décrit un billet par **4 mesures** calculées sur son image :

| Colonne | Signification |
|---|---|
| `variance` | variance de l'image transformée en ondelettes |
| `skewness` | asymétrie |
| `curtosis` | aplatissement |
| `entropy` | entropie de l'image |
| `classe` | **0 = authentique**, **1 = contrefait** |

À partir des 4 mesures, le réseau doit prédire la classe. C'est un problème de **classification binaire supervisée** : on connaît la bonne réponse pour chaque billet, et la réponse est une catégorie.

- 1 372 billets, dont 762 authentiques (55,5 %) et 610 contrefaits (44,5 %) : les classes sont à peu près équilibrées.
- Aucune valeur manquante.

---

## 2. Contenu du dépôt

```
Projet_MLP/
├── main.py                            # tout le projet : exploration -> réseau -> évaluation -> expériences
├── data_banknote_authentication.txt   # les données (CSV sans en-tête, 1372 lignes)
├── prj                                # nos notes détaillées (explications, réponses aux questions du sujet)
└── README.md
```

---

## 3. Installation et lancement

### Prérequis

- Python 3.9 ou plus récent
- NumPy, Pandas, Matplotlib et scikit-learn

### Étapes

```bash
# 1. Récupérer le dépôt
git clone https://github.com/AnouarMeziani/Projet_MLP.git
cd Projet_MLP

# 2. Installer les bibliothèques
pip install numpy pandas matplotlib scikit-learn

# 3. Lancer le projet (depuis le dossier Projet_MLP, car le fichier de données est lu à cet endroit)
python main.py
```

### Ce qu'il faut savoir pendant l'exécution

- Le script affiche ses résultats dans la console, partie par partie.
- Plusieurs **fenêtres de graphiques** s'ouvrent l'une après l'autre (`plt.show()`). Le script **attend qu'on ferme chaque fenêtre** avant de continuer.
- Les graphiques s'ouvrent dans cet ordre :
  1. les histogrammes des 4 variables ;
  2. la courbe du coût du modèle principal ;
  3. la matrice de confusion du modèle principal ;
  4. les accuracies des 5 expériences (diagramme en barres) ;
  5. les courbes de coût des 5 expériences ;
  6. les matrices de confusion des 5 expériences.
- Deux images sont aussi enregistrées dans le dossier : `cout_experiences.png` et `confusion_experiences.png`.
- Pour tout exécuter **sans ouvrir de fenêtre**, par exemple sur un serveur, on peut lancer :

  ```bash
  MPLBACKEND=Agg python main.py          # Linux / macOS
  ```

  ```powershell
  $env:MPLBACKEND="Agg"; python main.py  # Windows PowerShell
  ```

La graine aléatoire est fixée (`np.random.seed(42)`) : on obtient **les mêmes résultats à chaque lancement**.

---

## 4. Comment le projet est réalisé, étape par étape

`main.py` suit les parties du sujet dans l'ordre.

### Partie 1 : exploration des données

On lit les données avec `pd.read_csv(..., header=None)`. Le fichier n'a pas de ligne d'en-tête : sans `header=None`, le premier billet serait pris pour les noms des colonnes.

Le script affiche ensuite :
- les 5 premières lignes ;
- les dimensions (1372, 5) ;
- le nombre de valeurs manquantes (0) ;
- la répartition des classes et les statistiques descriptives ;
- les histogrammes des 4 variables.

La variance et la skewness séparent déjà bien les deux classes. La curtosis et l'entropy se recouvrent beaucoup : aucune variable ne suffit seule, il faut que le réseau combine les quatre.

### Partie 2 : prétraitement

- On sépare `X` (les 4 mesures, de forme (1372, 4)) et `y` (la classe).
- On découpe les données en **80 % / 20 %** (`train_test_split`, `random_state=24`) :
  - **train** : 1097 billets, sur lesquels le réseau apprend ;
  - **test** : 275 billets, jamais vus pendant l'apprentissage, pour mesurer la généralisation.
- On standardise avec `StandardScaler` : chaque variable est ramenée à une moyenne de 0 et un écart-type de 1, pour qu'aucune ne domine les calculs.
- Le scaler est ajusté **sur le train uniquement** (`fit_transform`), puis appliqué au test (`transform`). Sinon, des informations du test fuiraient dans l'apprentissage (*data leakage*).

### Partie 3 : architecture 4 → 8 → 1

```
4 entrées  ──►  8 neurones cachés (ReLU)  ──►  1 neurone de sortie (sigmoïde)  ──►  P(billet contrefait)
```

| Paramètre | Forme | Nombre |
|---|---|---|
| `W1` | (4, 8) | 32 poids |
| `b1` | (1, 8) | 8 biais |
| `W2` | (8, 1) | 8 poids |
| `b2` | (1, 1) | 1 biais |
| **Total** | | **49 paramètres** (40 poids et 9 biais) |

- **ReLU(z) = max(0, z)** dans la couche cachée : elle rend le réseau non linéaire.
- **Sigmoïde σ(z) = 1 / (1 + e^(−z))** en sortie : elle renvoie une valeur entre 0 et 1, lue comme la probabilité que le billet soit contrefait.
- Les poids sont tirés **au hasard** (`np.random.randn`), pour que les 8 neurones n'apprennent pas tous la même chose. Les biais partent de 0.

### Partie 4 : propagation avant

Les 1097 billets du train passent en une seule fois, grâce aux produits de matrices :

| Étape | Formule | Forme |
|---|---|---|
| Somme pondérée cachée | `Z1 = X·W1 + b1` | (1097, 8) |
| Activation cachée | `A1 = ReLU(Z1)` | (1097, 8) |
| Somme pondérée de sortie | `Z2 = A1·W2 + b2` | (1097, 1) |
| Probabilité prédite | `A2 = σ(Z2)` | (1097, 1) |

### Partie 5 : fonction de coût (Binary Cross-Entropy)

```
J = −(1/m) · Σ [ y·log(ŷ) + (1 − y)·log(1 − ŷ) ]
```

Le coût punit fortement une prédiction **sûre d'elle et fausse**. Les probabilités sont bornées (`np.clip`) pour éviter `log(0)`. Le coût est enregistré à chaque époque pour tracer sa courbe.

### Partie 6 : rétropropagation et descente de gradient

On remonte l'erreur de la sortie vers l'entrée :

| Gradient | Formule |
|---|---|
| erreur de sortie | `dZ2 = A2 − y` (les dérivées de la sigmoïde et de la BCE se simplifient) |
| poids et biais de sortie | `dW2 = A1ᵀ·dZ2 / m`, `db2 = moyenne(dZ2)` |
| erreur cachée | `dZ1 = (dZ2·W2ᵀ) × (Z1 > 0)` (`Z1 > 0` est la dérivée de ReLU) |
| poids et biais cachés | `dW1 = Xᵀ·dZ1 / m`, `db1 = moyenne(dZ1)` |

Puis chaque paramètre fait un petit pas qui réduit le coût : **`W ← W − η · dW`** (de même pour `b1`, `W2` et `b2`).

Le modèle principal utilise **η = 0,01** et **1000 époques**. Une époque correspond à : propagation avant, calcul du coût, rétropropagation, mise à jour.

### Partie 7 : évaluation sur le test

On applique le réseau entraîné aux 275 billets de test. Une probabilité **≥ 0,5** donne la classe « contrefait », sinon « authentique ». On calcule ensuite :
- l'**accuracy**, la **précision**, le **rappel** et le **F1-score** (la classe positive est 1, le billet contrefait) ;
- la **matrice de confusion**, affichée avec `ConfusionMatrixDisplay`.

### Comparaison avec scikit-learn

Même réseau 4-8-1, mêmes données standardisées :

```python
MLPClassifier(hidden_layer_sizes=(8,), activation='relu', solver='adam',
              max_iter=1000, random_state=42)
```

### Partie 8 : les 5 expériences

On garde le même code, la même graine, le même découpage et 1000 époques. Seuls changent le nombre de neurones cachés et le taux d'apprentissage :

| Expérience | Neurones cachés | η |
|---|---|---|
| 1 | 4 | 0,01 |
| 2 | 8 | 0,01 |
| 3 | 16 | 0,01 |
| 4 | 8 | 0,1 |
| 5 | 16 | 0,1 |

---

## 5. Résultats

### Modèle principal (4-8-1, η = 0,01, 1000 époques)

Le coût passe de **1,524** à **0,164** et diminue encore à la fin : l'apprentissage n'est pas terminé.

| Accuracy | Précision | Rappel | F1-score |
|---|---|---|---|
| **97,45 %** | 96,12 % | 98,41 % | 97,25 % |

Matrice de confusion sur le test (lignes = classe réelle, colonnes = classe prédite) :

| | prédit authentique | prédit contrefait |
|---|---|---|
| **réel authentique** | 144 | 5 |
| **réel contrefait** | 2 | 124 |

Il y a 7 erreurs sur 275 (2,55 %) : 5 vrais billets refusés et 2 faux billets acceptés.

### Tableau comparatif des 5 expériences

| Exp | Neurones | η | Coût final | Accuracy test | Précision | Rappel | F1 | Erreurs (FP / FN) |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 0,01 | 0,2681 | 90,55 % | 90,98 % | 88,10 % | 89,52 % | 11 / 15 |
| 2 | 8 | 0,01 | 0,1638 | 97,45 % | 96,12 % | 98,41 % | 97,25 % | 5 / 2 |
| 3 | 16 | 0,01 | 0,0661 | 99,64 % | 99,21 % | 100 % | 99,60 % | 1 / 0 |
| **4** | **8** | **0,1** | **0,0134** | **100 %** | **100 %** | **100 %** | **100 %** | **0 / 0** |
| 5 | 16 | 0,1 | 0,0109 | 100 % | 100 % | 100 % | 100 % | 0 / 0 |

**Ce qu'on en retient :**
- **Meilleure configuration : l'expérience 4** (8 neurones, η = 0,1). C'est la plus simple qui atteint 100 %.
- **Le taux d'apprentissage est le réglage le plus important ici.** Avec η = 0,01, le coût baisse encore à la 1000e époque, donc le réseau n'a pas fini d'apprendre. Avec 8 neurones et η = 0,01, il faut environ 10 000 époques pour atteindre le même coût qu'avec η = 0,1 en 1000 époques.
- **Plus de neurones** donne un coût plus bas à η = 0,01 (90,55 % → 97,45 % → 99,64 %). À η = 0,1, 8 ou 16 neurones donnent le même résultat.
- **Pas de surapprentissage :** les accuracies sur le train et sur le test restent proches pour chaque expérience.

### Notre MLP comparé à scikit-learn

| | Notre MLP (η = 0,01) | scikit-learn (Adam) |
|---|---|---|
| Accuracy test | 97,45 % (7 erreurs) | 100 % (0 erreur) |
| F1-score | 0,9725 | 1,0000 |
| Itérations | 1000 | 372 (arrêt automatique) |
| Coût final (train) | 0,1638 | 0,0258 |
| Temps d'entraînement | environ 0,15 s | environ 0,6 s |

scikit-learn fait mieux que notre **modèle principal**, mais pas mieux que nos expériences 4 et 5, qui atteignent aussi 100 %. L'écart vient de l'entraînement, pas du code :
- notre modèle principal s'arrête à 1000 époques avec un petit pas (η = 0,01) ;
- scikit-learn utilise l'optimiseur Adam et s'arrête tout seul quand le coût ne baisse plus.

Notre version est plus rapide ici, car elle ne fait qu'une mise à jour par époque. Sur un jeu de données aussi petit, cet écart de temps compte peu.

---

## 6. Limites

- Le test est petit (275 billets) : un billet représente 0,36 %, donc un écart de 1 ou 2 erreurs entre deux modèles n'est pas significatif.
- Chaque expérience n'utilise qu'une seule initialisation (graine 42) : on ne mesure pas la variation due aux poids de départ.
- Les données sont presque séparables, donc des scores proches de 100 % ne disent pas grand-chose sur des problèmes plus difficiles.
- Le jeu contient 24 lignes en double, dont 3 billets du test qui ont une copie exacte dans le train : le score de test est très légèrement optimiste.

Les explications détaillées et les réponses à toutes les questions du sujet sont dans le fichier [`prj`](prj).
