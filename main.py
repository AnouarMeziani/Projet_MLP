#PART1:Exploration et analyse des données
import pandas as pd  # Importer pandas pour manipuler les données sous forme de tableau
import matplotlib.pyplot as plt #pour créer des graphiques
from sklearn.model_selection import train_test_split  # Importer la fonction pour séparer les données
from sklearn.preprocessing import StandardScaler
import numpy as np #import numpy as np  
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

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

W1 = np.random.randn(input_size, hidden_size)  # Initialiser aléatoirement les poids entre les entrées et la couche cachée
b1 = np.zeros((1, hidden_size))  # Initialiser à zéro les biais des huit neurones cachés
W2 = np.random.randn(hidden_size, output_size)  # Initialiser aléatoirement les poids entre la couche cachée et la sortie
b2 = np.zeros((1, output_size))  # Initialiser à zéro le biais du neurone de sortie

# y_train shape is (1097,) while A2 will be (1097,1), so we reshape y_train
y_train = y_train.to_numpy().reshape(-1, 1)  # Transformer les étiquettes en une colonne

learning_rate = 0.01  # Définir le taux d'apprentissage
epochs = 1000  # Définir le nombre de cycles d'entraînement
m = X_train.shape[0]  # Récupérer le nombre d'exemples d'entraînement

# Repeat forward propagation, loss, backpropagation and gradient descent for each epoch
for epoch in range(epochs):

    # Propagation avant: Calculate hidden weighted sum (Z1) -> Apply ReLU -> Calculate output weighted sum (Z2) -> Apply sigmoid

    Z1 = np.dot(X_train, W1) + b1  # Calculer la somme pondérée des entrées et ajouter les biais
    A1 = np.maximum(0, Z1)  # Appliquer ReLU pour annuler les valeurs négatives
    Z2 = np.dot(A1, W2) + b2  # Calculer la somme pondérée de la couche de sortie
    A2 = 1 / (1 + np.exp(-Z2))  # Appliquer la fonction sigmoïde pour obtenir les probabilités prédites

    # Utiliser la Binary Cross-Entropy pour calculer l'erreur du réseau
    A2 = np.clip(A2, 1e-15, 1 - 1e-15)  # Limiter les probabilités pour éviter les erreurs numériques
    loss = -np.mean(y_train * np.log(A2) + (1 - y_train) * np.log(1 - A2))  # Calculer la perte moyenne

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
    b2 -= learning_rate * db2  # Mettre à jour le biais de la couche de sortie

    # Display the loss every 100 epochs to monitor training
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")  # Afficher l'époque et la valeur de la perte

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
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Authentique", "Conterfait"])
disp.plot(cmap="Blues")
plt.show()