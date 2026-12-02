
# ============================================================
# PROGETTO 1 - MODULO 4
# COMPUTER VISION PER LA SMART AGRICULTURE
#
# Obiettivo:
# Costruire e addestrare un modello di classificazione
# delle immagini utilizzando Transfer Learning con ResNet50.
#
# Il dataset utilizzato è simulato, come richiesto dalla traccia.
# ============================================================


# ============================================================
# IMPORTAZIONE DELLE LIBRERIE
# ============================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam


# ============================================================
# 1. IMPOSTAZIONE DELLA RIPRODUCIBILITÀ
# ============================================================

# Definiamo un seme casuale.
# Utilizzando lo stesso SEED possiamo ottenere risultati
# ripetibili durante le diverse esecuzioni.

SEED = 42

# Impostiamo il seme per Python, NumPy e TensorFlow.
tf.keras.utils.set_random_seed(SEED)

# Richiediamo a TensorFlow di utilizzare operazioni deterministiche.
tf.config.experimental.enable_op_determinism()


# ============================================================
# 2. CONFIGURAZIONE DEL PROGETTO
# ============================================================

# Dimensioni delle immagini:
# 224 pixel di altezza, 224 di larghezza e 3 canali RGB.

IMG_SHAPE = (224, 224, 3)

# Numero di categorie da classificare.
# Esempi: grano, mais, soia, riso e terreno vuoto.

NUM_CLASSI = 5

# Numero totale di immagini simulate.
NUM_CAMPIONI = 200

# Numero di immagini elaborate per ogni gruppo (batch).
BATCH_SIZE = 32

# Numero di passaggi completi sui dati di addestramento.
EPOCHS = 5


# Percorso della cartella in cui si trova questo script.
# I grafici PNG verranno salvati direttamente in questa cartella.

CARTELLA_PROGETTO = Path(__file__).resolve().parent


# ============================================================
# 3. GENERAZIONE DEI DATI AGRICOLI SIMULATI
# ============================================================

def genera_dati_agricoli(num_campioni, img_shape, num_classi):
    """
    Genera un dataset fittizio di immagini agricole e le relative
    etichette in formato One-Hot Encoding.

    Parametri:
        num_campioni: numero di immagini da generare.
        img_shape: dimensioni delle immagini.
        num_classi: numero di categorie da classificare.

    Restituisce:
        X: array contenente le immagini simulate.
        y: array contenente le etichette One-Hot.
    """

    # Generiamo immagini composte da valori casuali tra 0 e 1.

    X = np.random.rand(
        num_campioni, *img_shape
    ).astype(np.float32)

    # Generiamo casualmente un indice di classe per ogni immagine.

    indici_classi = np.random.choice(
        num_classi,
        size=num_campioni
    )

    # Creiamo le etichette in formato One-Hot.

    y = np.eye(
        num_classi,
        dtype=np.float32
    )[indici_classi]

    # Restituiamo entrambi gli array.
    return X, y


# Generiamo il dataset utilizzando i parametri configurati.

X_train, y_train = genera_dati_agricoli(
    NUM_CAMPIONI,
    IMG_SHAPE,
    NUM_CLASSI
)


# Visualizziamo alcune informazioni per verificare
# che il dataset sia stato generato correttamente.

print("\n========== INFORMAZIONI DATASET ==========")

print("Dimensioni immagini:", X_train.shape)
print("Dimensioni etichette:", y_train.shape)
print("Prima etichetta One-Hot:", y_train[0])

print("=" * 43)


# ============================================================
# 4. COSTRUZIONE DEL MODELLO RESNET50
# ============================================================

def costruisci_modello_resnet(input_shape, num_classi):
    """
    Costruisce un modello di classificazione basato su ResNet50.

    La rete preaddestrata viene utilizzata come base
    per estrarre le caratteristiche delle immagini.
    """

    # --------------------------------------------------------
    # 4.1 CARICAMENTO DELLA RETE PRE-ADDESTRATA
    # --------------------------------------------------------

    # Carichiamo ResNet50 utilizzando i pesi già appresi
    # durante l'addestramento sul dataset ImageNet.
    #
    # include_top=False esclude il classificatore originale
    # utilizzato per distinguere le 1000 categorie di ImageNet.
    #
    # input_shape definisce le dimensioni delle immagini.

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape
    )

    # Congeliamo i pesi della rete di base.

    base_model.trainable = False


    # --------------------------------------------------------
    # 4.2 ESTRAZIONE DELLE CARATTERISTICHE
    # --------------------------------------------------------

    # Recuperiamo l'output prodotto da ResNet50.

    x = base_model.output


    # --------------------------------------------------------
    # 4.3 GLOBAL AVERAGE POOLING
    # --------------------------------------------------------

    # Calcoliamo la media dei valori di ogni mappa
    # di caratteristiche 7x7.

    x = GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)


    # --------------------------------------------------------
    # 4.4 DROPOUT
    # --------------------------------------------------------

    # Introduciamo Dropout con un tasso del 30%.

    x = Dropout(0.3)(x)


    # --------------------------------------------------------
    # 4.5 CLASSIFICATORE FINALE
    # --------------------------------------------------------

    # Creiamo il livello Dense finale.

    outputs = Dense(
        num_classi,
        activation="softmax",
        name="classificazione"
    )(x)


    # --------------------------------------------------------
    # 4.6 CREAZIONE DEL MODELLO COMPLETO
    # --------------------------------------------------------

    # Colleghiamo l'input originale di ResNet50

    model = tf.keras.Model(
        inputs=base_model.input,
        outputs=outputs,
        name="resnet50_smart_agriculture"
    )

    return model


# ============================================================
# 5. CREAZIONE E RIEPILOGO DEL MODELLO
# ============================================================

# Richiamiamo la funzione per costruire il modello completo.

model = costruisci_modello_resnet(
    IMG_SHAPE,
    NUM_CLASSI
)

# Stampiamo il riepilogo dell'architettura.

print("\n" + "=" * 60)
print("MODELLO RESNET50 - SMART AGRICULTURE")
print("=" * 60)

model.summary()


# ============================================================
# 6. COMPILAZIONE DEL MODELLO
# ============================================================

# Prima di iniziare l'addestramento dobbiamo configurare
# l'ottimizzatore, la funzione di perdita e le metriche.

model.compile(

    # Adam aggiorna i pesi allenabili della rete
    # per cercare di ridurre progressivamente l'errore.
    #
    # Learning rate: determina l'entità degli aggiornamenti.

    optimizer=Adam(learning_rate=0.001),

    # Categorical Crossentropy misura l'errore
    # nelle classificazioni multiclasse con etichette One-Hot.

    loss="categorical_crossentropy",

    # Accuracy misura la percentuale di classificazioni corrette.

    metrics=["accuracy"]
)


print("\nModello compilato correttamente.")
print("Optimizer: Adam")
print("Learning rate: 0.001")
print("Loss: Categorical Crossentropy")
print("Metriche: Accuracy")


# ============================================================
# 7. ADDESTRAMENTO DEL MODELLO
# ============================================================

# Avviamo l'addestramento utilizzando il dataset simulato.

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2
)


# ============================================================
# 8. RECUPERO DELLE EPOCHE E DELLE METRICHE
# ============================================================

# Ricaviamo il numero effettivo di epoche completate.

numero_epoche = len(history.history["accuracy"])

# Creiamo una sequenza numerica da 1 al numero di epoche.
# Questa sequenza verrà utilizzata sull'asse orizzontale
# dei grafici.

epoche = range(1, numero_epoche + 1)


# ============================================================
# 9. VISUALIZZAZIONE E SALVATAGGIO DELL'ACCURACY
# ============================================================

# Creiamo una nuova figura per rappresentare l'Accuracy.

plt.figure(figsize=(10, 5))

# Accuracy sui dati di addestramento.
plt.plot(
    epoche,
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

# Accuracy sui dati di validazione.
plt.plot(
    epoche,
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

# Aggiungiamo titolo e nomi degli assi.
plt.title("Andamento dell'Accuracy")
plt.xlabel("Epoche")
plt.ylabel("Accuracy")

# Mostriamo la legenda.
plt.legend()

# Aggiungiamo la griglia.
plt.grid(True, alpha=0.3)

# Mostriamo sull'asse X soltanto i numeri interi delle epoche.
plt.xticks(list(epoche))

# Adattiamo automaticamente gli spazi della figura.
plt.tight_layout()

# Salviamo il grafico in formato PNG.


percorso_accuracy = CARTELLA_PROGETTO / "andamento_accuracy.png"

plt.savefig(
    percorso_accuracy,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nGrafico Accuracy salvato in: {percorso_accuracy}")


# ============================================================
# 10. VISUALIZZAZIONE E SALVATAGGIO DELLA LOSS
# ============================================================

# Creiamo una seconda figura dedicata alla Loss.

plt.figure(figsize=(10, 5))

# Loss sui dati di addestramento.
plt.plot(
    epoche,
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

# Loss sui dati di validazione.
plt.plot(
    epoche,
    history.history["val_loss"],
    marker="o",
    label="Validation Loss"
)

# Aggiungiamo titolo e nomi degli assi.
plt.title("Andamento della Loss")
plt.xlabel("Epoche")
plt.ylabel("Loss")

# Mostriamo la legenda.
plt.legend()

# Aggiungiamo la griglia.
plt.grid(True, alpha=0.3)

# Impostiamo i numeri interi sull'asse delle epoche.
plt.xticks(list(epoche))

# Adattiamo gli spazi della figura.
plt.tight_layout()

# Salviamo il grafico in formato PNG.

percorso_loss = CARTELLA_PROGETTO / "andamento_loss.png"

plt.savefig(
    percorso_loss,
    dpi=300,
    bbox_inches="tight"
)

print(f"Grafico Loss salvato in: {percorso_loss}")


# Visualizziamo entrambe le figure.
plt.show()


# ============================================================
# 11. ANALISI DELLE METRICHE PER OGNI EPOCA
# ============================================================

# history.history contiene un dizionario con quattro liste:
#
# accuracy:       accuratezza sul training.
# loss:           errore sul training.
# val_accuracy:  accuratezza sulla validazione.
# val_loss:      errore sulla validazione.
#
# Utilizziamo un ciclo for per leggere i risultati
# di tutte le epoche senza scrivere ogni istruzione più volte.

print("\n========== RISULTATI PER EPOCA ==========")

for i in range(numero_epoche):

    print(f"\nEpoca {i + 1}")

    print(
        f"Accuracy: {history.history['accuracy'][i]:.2%}"
    )

    print(
        f"Validation Accuracy: {history.history['val_accuracy'][i]:.2%}"
    )

    print(
        f"Loss: {history.history['loss'][i]:.4f}"
    )

    print(
        f"Validation Loss: {history.history['val_loss'][i]:.4f}"
    )


# ============================================================
# 12. INDIVIDUAZIONE DELLE MIGLIORI EPOCHE
# ============================================================

# Convertiamo le metriche di validazione in array NumPy.

val_accuracy = np.array(history.history["val_accuracy"])
val_loss = np.array(history.history["val_loss"])


# ------------------------------------------------------------
# 12.1 ACCURACY MASSIMA
# ------------------------------------------------------------

# np.max individua il valore massimo della Validation Accuracy.

accuracy_massima = np.max(val_accuracy)


# ------------------------------------------------------------
# 12.2 LOSS MINIMA
# ------------------------------------------------------------

# np.min individua il valore minimo della Validation Loss.

loss_minima = np.min(val_loss)


# ------------------------------------------------------------
# 12.3 RICERCA DI TUTTE LE EPOCHE MIGLIORI
# ------------------------------------------------------------.

epoche_accuracy = np.where(
    np.isclose(val_accuracy, accuracy_massima)
)[0] + 1

epoche_loss = np.where(
    np.isclose(val_loss, loss_minima)
)[0] + 1


# ============================================================
# 13. RIEPILOGO FINALE DELL'ADDESTRAMENTO
# ============================================================

# Stampiamo un riepilogo automatico con i risultati migliori.

print("\n" + "=" * 50)
print("RIEPILOGO ADDESTRAMENTO")
print("=" * 50)

print(f"Validation Accuracy massima: {accuracy_massima:.2%}")
print(f"Epoche raggiunte: {epoche_accuracy}")

print(f"Validation Loss minima: {loss_minima:.4f}")
print(f"Epoche raggiunte: {epoche_loss}")

print("=" * 50)


# ============================================================
# FINE DEL PROGETTO
# ============================================================
