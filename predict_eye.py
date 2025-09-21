import tensorflow as tf

# Charger ton modèle sauvegardé
model = tf.keras.models.load_model("eye_state_cnn_model.keras")

print("✅ Modèle chargé avec succès !")
