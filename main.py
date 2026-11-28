#PART1:Exploration et analyse des données
import pandas as pd  # Importer pandas pour manipuler les données sous forme de tableau
import matplotlib.pyplot as plt #pour créer des graphiques
from sklearn.model_selection import train_test_split  # Importer la fonction pour séparer les données
from sklearn.preprocessing import StandardScaler
import numpy as np #import numpy as np  
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score  # Importer les métriques d'évaluation
from sklearn.neural_network import MLPClassifier  # Importer le réseau de neurones Scikit-learn
data = pd.read_csv("data_banknote_authentication.txt", header=None)  # header=None évite que la première ligne de données soit prise pour des noms de colonnes
print(data.head(5))  # Afficher les cinq premières lignes pour vérifier le contenu du jeu de données
print(data.shape)  # Afficher le nombre de lignes et de colonnes
print(data.isnull().sum().sum()) #Le premier sum() travaille sur un DataFrame et calcule les valeurs manquantes par colonne. Il retourne une Series. Le deuxième sum() additionne les valeurs de cette Series pour obtenir le total.
# series c-à-d one single column 
# ex data[4] gives the entire column 
print(data[4].value_counts()) #value counts gives nbr of appearances of each distinct value 
print(data.describe()) ## Calculer les statistiques
data.iloc[:, :4].hist(bins=20, figsize=(10, 8))  # Tracer les histogrammes des quatre variables explicatives
plt.tight_layout()  # Ajuster l'espace entre les graphiques
plt.show()  # Afficher les graphiques
#Q1 Il s'agit d'un problème de classification supervisée car le modèle apprend à partir de données étiquetées. Chaque billet possède une classe connue (authentique ou contrefait), et l'objectif est de prédire la classe de nouveaux billets.
#Q2 Les quatre variables sont considérées comme explicatives car elles décrivent les caractéristiques numériques des billets. Elles servent d'entrées au modèle pour prédire la variable cible « Class ».
#Q3 Il est important d'étudier la distribution des classes afin de vérifier si le jeu de données est équilibré. Un déséquilibre peut favoriser la classe majoritaire et conduire à un modèle qui prédit mal la classe minoritaire, même avec une bonne précision globale.


#PART2:Prétraitement des données 
X=data.iloc[:, :4]
y=data.iloc[:, 4]
print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=24)  # Séparer les données en ensembles d'entraînement et de test

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)#afficher les dimensions des données entr et test

#Features with larger numerical scales can disproportionately influence calculations.
#Normalisation: forces values into a fixed range, usually 0 to 1.
#Standardisation: centres values around 0, measured in standard deviations.
scaler=StandardScaler()
# X=[2,4,6,8] for each the std is x-mean of the feature/standard deviation of the whole feature(column)

X_train= scaler.fit_transform(X_train)#X_train = scaler.fit_transform(X_train)  # Calculer les statistiques des données d'entraînement et les standardiser
X_test=scaler.transform(X_test)#X_test = scaler.transform(X_test)  # Standardiser les données de test avec les statistiques de l'entraînement



# PART3: Neural network
# 4--8--1
# 4 inputs -> 8 neurons in the hidden layer -> 1 output neuron
# Binary classification problem -> one output neuron to produce a probability between 0 and 1
# ReLU in the hidden layer, sigmoid in the output layer to interpret the output as the probability of class 1 (counterfeit)
# 40 weights (32 + 8) and 9 biases (8 + 1)

input_size = 4
hidden_size = 8
output_size = 1

np.random.seed(42)  # graine fixée : mêmes résultats à chaque exécution
W1 = np.random.randn(input_size, hidden_size)  # Initialiser aléatoirement les poids entre les entrées et la couche cachée
b1 = np.zeros((1, hidden_size))  # Initialiser à zéro les biais des huit neurones cachés
W2 = np.random.randn(hidden_size, output_size)  # Initialiser aléatoirement les poids entre la couche cachée et la sortie
b2 = np.zeros((1, output_size))  # Initialiser à zéro le biais du neurone de sortie

# y_train shape is (1097,) while A2 will be (1097,1), so we reshape y_train
y_train = y_train.to_numpy().reshape(-1, 1)  # Transformer les étiquettes en une colonne

learning_rate = 0.01  # Définir le taux d'apprentissage
epochs = 1000  # Définir le nombre de cycles d'entraînement
m = X_train.shape[0]  # Récupérer le nombre d'exemples d'entraînement
loss_history = []  # Créer une liste pour enregistrer le coût à chaque époque
import time
t0 = time.perf_counter()  # début du chronomètre d'entraînement

# Repeat forward propagation, loss, backpropagation and gradient descent for each epoch
for epoch in range(epochs):

    # Propagation avant: Calculate hidden weighted sum (Z1) -> Apply ReLU -> Calculate output weighted sum (Z2) -> Apply sigmoid

    Z1 = np.dot(X_train, W1) + b1  # Calculer la somme pondérée des entrées et ajouter les biais
    A1 = np.maximum(0, Z1)  # Appliquer ReLU pour annuler les valeurs négatives
    Z2 = np.dot(A1, W2) + b2  # Calculer la somme pondérée de la couche de sortie
    A2 = 1 / (1 + np.exp(-np.clip(Z2, -500, 500)))  # Appliquer la fonction sigmoïde pour obtenir les probabilités prédites

    # Utiliser la Binary Cross-Entropy pour calculer l'erreur du réseau
    A2 = np.clip(A2, 1e-15, 1 - 1e-15)  # Limiter les probabilités pour éviter les erreurs numériques
    loss = -np.mean(y_train * np.log(A2) + (1 - y_train) * np.log(1 - A2))  # Calculer la perte moyenne
    loss_history.append(loss)  # Enregistrer la valeur du coût à chaque époque

    # Backpropagation: Calculate gradients to determine how to update the weights and biases

    dZ2 = A2 - y_train  # Calculer le signal d'erreur de la couche de sortie

    dW2 = np.dot(A1.T, dZ2) / m  # Calculer le gradient moyen des poids de sortie

    # Gradient measures the effect of changing a weight on the loss (positive -> increasing weight increases loss locally; negative -> increasing weight decreases loss locally)

    db2 = np.sum(dZ2, axis=0, keepdims=True) / m  # Calculer le gradient moyen du biais de sortie

    # dW2: calculates 8 gradients because we have 8 weights; db2: calculates 1 gradient because we have 1 bias

    dZ1 = np.dot(dZ2, W2.T) * (Z1 > 0)  # Propager l'erreur vers la couche cachée en tenant compte de la dérivée de ReLU
    dW1 = np.dot(X_train.T, dZ1) / m  # Calculer le gradient moyen des poids de la couche cachée
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m  # Calculer le gradient moyen des biais de la couche cachée

    # Gradient descent: Update weights and biases using the calculated gradients

    W1 -= learning_rate * dW1  # Mettre à jour les poids de la couche cachée
    b1 -= learning_rate * db1  # Mettre à jour les biais de la couche cachée
    W2 -= learning_rate * dW2  # Mettre à jour les poids de la couche de sortie
    b2 -= learning_rate * db2  # Mettre à jour le biais de sortie

    # Display the loss every 100 epochs to monitor training
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")  # Afficher l'époque et la valeur de la perte

train_time = time.perf_counter() - t0  # durée de l'entraînement de notre MLP
print(f"Temps d'entraînement : {train_time:.3f} s")
print("Premières valeurs prédites (train) :", A2[:10].ravel().round(3))
print("Vraies classes correspondantes     :", y_train[:10].ravel())

# Visualisation of the cost evolution during training

plt.figure(figsize=(8, 5))  # Définir la taille du graphique
plt.plot(loss_history)  # Tracer l'évolution du coût
plt.xlabel("Epochs")  # Nommer l'axe horizontal
plt.ylabel("Binary Cross-Entropy")  # Nommer l'axe vertical
plt.title("Evolution of the cost during training")  # Ajouter un titre
plt.grid(True)  # Ajouter une grille
plt.show()  # Afficher le graphique

#PART4: Evaluation du réseau de neurons Now, we want to check how well it actually learned.
Z1_test = np.dot(X_test, W1) + b1  # Calculer la somme pondérée de la couche cachée sur les données de test
A1_test = np.maximum(0, Z1_test)  # Appliquer la fonction ReLU à la couche cachée
Z2_test = np.dot(A1_test, W2) + b2  # Calculer la somme pondérée de la couche de sortie
A2_test = 1 / (1 + np.exp(-Z2_test))  # Appliquer la sigmoïde pour obtenir les probabilités prédites

y_pred = (A2_test >= 0.5).astype(int)  # Transformer les probabilités prédites en classes (0 ou 1) avec un seuil de 0.5

# Calculate accuracy: measures the percentage of predictions that our model got right

accuracy = np.mean(y_pred == y_test.to_numpy().reshape(-1, 1)) * 100  # Calculer le pourcentage de prédictions correctes
print(f"Accuracy: {accuracy:.2f}%")  # Afficher la précision du modèle en pourcentage

#PART5: Matrice de confusion

cm = confusion_matrix(y_test, y_pred) # Calculer la matrice de confusion à partir des vraies classes et des prédictions
print("Confusion Matrix")
print(cm)

#PART6: Visualisation de la matrice de confusion en graph 
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels =["Authentique", "Contrefait"])
disp.plot(cmap="Blues")
plt.show()

#Part 7: Évaluation du modèle



y_test_np = y_test.to_numpy().ravel()  # Transformer les vraies étiquettes de test en tableau 1D
y_pred_np = y_pred.ravel()  # Transformer les prédictions en tableau 1D

accuracy = accuracy_score(y_test_np, y_pred_np)  # Calculer la proportion de prédictions correctes
precision = precision_score(y_test_np, y_pred_np)  # Calculer la précision des prédictions de la classe 1
recall = recall_score(y_test_np, y_pred_np)  # Calculer le rappel de la classe 1
f1 = f1_score(y_test_np, y_pred_np)  # Calculer le F1-score de la classe 1
cm = confusion_matrix(y_test_np, y_pred_np)  # Calculer la matrice de confusion

print("Accuracy:", round(accuracy * 100, 2), "%")  # Afficher le pourcentage de prédictions correctes
print("Precision:", round(precision * 100, 2), "%")  # Afficher la précision en pourcentage
print("Recall:", round(recall * 100, 2), "%")  # Afficher le rappel en pourcentage
print("F1-score:", round(f1 * 100, 2), "%")  # Afficher le F1-score en pourcentage
print("Confusion Matrix:")  # Afficher le titre de la matrice de confusion
print(cm)  # Afficher les valeurs de la matrice

# ---------- Comparaison avec scikit-learn ----------
skl = MLPClassifier(hidden_layer_sizes=(8,), activation='relu', solver='adam',
                    max_iter=1000, random_state=42)
t0 = time.perf_counter()
skl.fit(X_train, y_train.ravel())  # scikit-learn veut y en 1D, d'où le ravel()
skl_time = time.perf_counter() - t0
y_pred_skl = skl.predict(X_test)

comparison = pd.DataFrame({
    "Notre MLP": [accuracy, precision, recall, f1, train_time],
    "scikit-learn": [accuracy_score(y_test_np, y_pred_skl), precision_score(y_test_np, y_pred_skl),
                     recall_score(y_test_np, y_pred_skl), f1_score(y_test_np, y_pred_skl), skl_time],
}, index=["Accuracy", "Précision", "Rappel", "F1-score", "Temps (s)"])
print(comparison.round(4))
print("Itérations scikit-learn :", skl.n_iter_, "| coût final :", round(skl.loss_, 4))
print("Matrice de confusion scikit-learn :")
print(confusion_matrix(y_test_np, y_pred_skl))

# PART8: Experimentations et amélioration

experiments = [(4, 0.01), (8, 0.01), (16, 0.01), (8, 0.1), (16, 0.1)]  # Définir les cinq configurations à tester

results = []  # Créer une liste pour stocker les résultats de chaque expérience
loss_curves = {}  # coût de chaque époque pour chaque expérience (pour les courbes)

for hidden_size, learning_rate in experiments:  # Parcourir chaque configuration du réseau

    np.random.seed(42)  # Fixer la graine aléatoire pour rendre l'initialisation reproductible

    W1 = np.random.randn(4, hidden_size)  # Initialiser les poids entre l'entrée et la couche cachée
    b1 = np.zeros((1, hidden_size))  # Initialiser les biais de la couche cachée à zéro
    W2 = np.random.randn(hidden_size, 1)  # Initialiser les poids entre la couche cachée et la sortie
    b2 = np.zeros((1, 1))  # Initialiser le biais de sortie à zéro

    m = X_train.shape[0]  # Récupérer le nombre d'exemples d'entraînement

    loss_hist = []  # coût de cette expérience, époque par époque
    for epoch in range(1000):  # Entraîner le réseau pendant 1000 époques

        Z1 = np.dot(X_train, W1) + b1  # Calculer la somme pondérée de la couche cachée
        A1 = np.maximum(0, Z1)  # Appliquer ReLU
        Z2 = np.dot(A1, W2) + b2  # Calculer la somme pondérée de la couche de sortie
        A2 = 1 / (1 + np.exp(-np.clip(Z2, -500, 500)))  # Appliquer la sigmoïde avec protection numérique

        A2 = np.clip(A2, 1e-15, 1 - 1e-15)  # Éviter les logarithmes de zéro dans la fonction de coût
        loss = -np.mean(y_train * np.log(A2) + (1 - y_train) * np.log(1 - A2))  # Calculer la Binary Cross-Entropy
        loss_hist.append(loss)  # enregistrer le coût de l'époque

        dZ2 = A2 - y_train  # Calculer l'erreur de la couche de sortie
        dW2 = np.dot(A1.T, dZ2) / m  # Calculer le gradient des poids de sortie
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m  # Calculer le gradient du biais de sortie

        dZ1 = np.dot(dZ2, W2.T) * (Z1 > 0)  # Propager l'erreur vers la couche cachée avec la dérivée de ReLU
        dW1 = np.dot(X_train.T, dZ1) / m  # Calculer le gradient des poids de la couche cachée
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m  # Calculer le gradient des biais de la couche cachée

        W1 -= learning_rate * dW1  # Mettre à jour les poids de la couche cachée
        b1 -= learning_rate * db1  # Mettre à jour les biais de la couche cachée
        W2 -= learning_rate * dW2  # Mettre à jour les poids de la sortie
        b2 -= learning_rate * db2  # Mettre à jour le biais de sortie
    loss_curves[(hidden_size, learning_rate)] = loss_hist  # garder la courbe de cette expérience

    Z1_test = np.dot(X_test, W1) + b1  # Calculer la couche cachée sur les données de test
    A1_test = np.maximum(0, Z1_test)  # Appliquer ReLU sur les données de test
    Z2_test = np.dot(A1_test, W2) + b2  # Calculer la sortie du réseau sur les données de test
    A2_test = 1 / (1 + np.exp(-np.clip(Z2_test, -500, 500)))  # Calculer les probabilités prédites

    y_pred_exp = (A2_test >= 0.5).astype(int).ravel()  # Transformer les probabilités en classes 0 ou 1
    y_test_exp = y_test.to_numpy().ravel()  # Transformer les vraies étiquettes en tableau 1D

    acc = accuracy_score(y_test_exp, y_pred_exp)  # Calculer l'accuracy
    prec = precision_score(y_test_exp, y_pred_exp, zero_division=0)  # Calculer la précision
    rec = recall_score(y_test_exp, y_pred_exp, zero_division=0)  # Calculer le rappel
    f1 = f1_score(y_test_exp, y_pred_exp, zero_division=0)  # Calculer le F1-score
    cm_exp = confusion_matrix(y_test_exp, y_pred_exp)  # Calculer la matrice de confusion

    results.append({  # Ajouter les résultats de l'expérience dans la liste
        "Neurons": hidden_size,  # Enregistrer le nombre de neurones cachés
        "Learning rate": learning_rate,  # Enregistrer le taux d'apprentissage
        "Accuracy": acc,  # Enregistrer l'accuracy
        "Precision": prec,  # Enregistrer la précision
        "Recall": rec,  # Enregistrer le rappel
        "F1-score": f1,  # Enregistrer le F1-score
        "Loss": loss,  # Enregistrer la dernière perte d'entraînement
        "Confusion Matrix": cm_exp  # Enregistrer la matrice de confusion
    })

    print(f"Experiment: {hidden_size} neurons, learning rate {learning_rate}")  # Afficher la configuration testée
    print("Accuracy:", round(acc * 100, 2), "%")  # Afficher l'accuracy en pourcentage
    print("Precision:", round(prec * 100, 2), "%")  # Afficher la précision en pourcentage
    print("Recall:", round(rec * 100, 2), "%")  # Afficher le rappel en pourcentage
    print("F1-score:", round(f1 * 100, 2), "%")  # Afficher le F1-score en pourcentage
    print("Loss:", round(loss, 4))  # Afficher la perte finale d'entraînement
    print("Confusion Matrix:")  # Afficher le titre de la matrice de confusion
    print(cm_exp)  # Afficher la matrice de confusion
    print("-" * 40)  # Séparer visuellement les résultats des expériences

    # Résumé des expériences

results_df = pd.DataFrame(results)  # Transformer les résultats en tableau

print("\nTableau comparatif des expériences")  # Afficher le titre
print(results_df.drop(columns=["Confusion Matrix"]).round(4))  # Afficher les résultats sans les matrices

# Comparaison graphique des accuracies

plt.figure(figsize=(8, 5))  # Définir la taille du graphique
plt.bar(range(1, len(results_df) + 1), results_df["Accuracy"] * 100)  # Comparer les accuracies
plt.xticks(range(1, len(results_df) + 1))  # Afficher les numéros des expériences
plt.xlabel("Expériences")  # Nommer l'axe horizontal
plt.ylabel("Accuracy (%)")  # Nommer l'axe vertical
plt.title("Comparaison des performances des expériences")  # Ajouter un titre
plt.ylim(0, 100)  # Fixer l'axe vertical entre 0 et 100
plt.show()  # Afficher le graphique

# Courbes d'évolution du coût des 5 expériences
plt.figure(figsize=(8, 5))
for (h, lr), hist in loss_curves.items():
    plt.plot(hist, label=f"{h} neurones, η = {lr}")
plt.yscale("log")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy")
plt.title("Evolution du coût selon les hyperparamètres")
plt.legend()
plt.grid(True)
plt.savefig("cout_experiences.png", dpi=200)
plt.show()

# Matrices de confusion des 5 expériences
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, r in zip(axes, results):
    ConfusionMatrixDisplay(r["Confusion Matrix"], display_labels=["Authentique", "Contrefait"]).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
    ax.set_title(f"{r['Neurons']} neurones, η = {r['Learning rate']}")
plt.tight_layout()
plt.savefig("confusion_experiences.png", dpi=200)
plt.show()