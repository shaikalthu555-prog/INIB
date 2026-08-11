import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# ==========================================
# 1. Load CIFAR-10 Dataset
# ==========================================

print("Loading CIFAR-10 dataset...")

(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

print("Dataset loaded successfully!")
print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)


# ==========================================
# 2. Class Names
# ==========================================

class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# ==========================================
# 3. Normalize Images
# ==========================================

x_train = x_train / 255.0
x_test = x_test / 255.0


# ==========================================
# 4. Create CNN Model
# ==========================================

model = models.Sequential([

    # First Convolutional Layer
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(32, 32, 3)
    ),

    layers.MaxPooling2D((2, 2)),

    # Second Convolutional Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Third Convolutional Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    # Convert feature maps into a vector
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(
        64,
        activation="relu"
    ),

    # Output Layer
    layers.Dense(
        10,
        activation="softmax"
    )
])


# ==========================================
# 5. Display Model Architecture
# ==========================================

model.summary()


# ==========================================
# 6. Compile Model
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 7. Train Model
# ==========================================

print("\nStarting model training...\n")

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    validation_data=(x_test, y_test)
)


# ==========================================
# 8. Evaluate Model
# ==========================================

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=2
)

print("\n================================")
print("Model Evaluation")
print("================================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ==========================================
# 9. Save Model
# ==========================================

model.save("model/cifar10_model.keras")

print("\nModel saved successfully!")
print("Location: model/cifar10_model.keras")


# ==========================================
# 10. Plot Training Accuracy
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("Training and Validation Accuracy")

plt.legend()

plt.savefig("model/accuracy.png")

plt.show()


# ==========================================
# 11. Plot Training Loss
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training and Validation Loss")

plt.legend()

plt.savefig("model/loss.png")

plt.show()


print("\nTraining completed successfully! 🎉")