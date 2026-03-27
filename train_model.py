import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, EfficientNetB0
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, BatchNormalization, Dense, 
    Dropout, GlobalAveragePooling2D, Input
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam, SGD

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_DIR = r"c:\Users\BINIL P\OneDrive\Desktop\major2\dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_STATE = 42
EPOCHS_PHASE_1 = 15
EPOCHS_PHASE_2 = 20
EPOCHS_CNN = 30
MODEL_SAVE_PATH = "best_banana_model.h5"

CLASSES = [
    "banana_healthy_leaf",
    "black_sigatoka",
    "bract_mosaic_virus",
    "insect_pest",
    "moko_disease",
    "panama_disease",
    "yellow_sigatoka"
]

# ==========================================
# DATA LOADING & PREPROCESSING
# ==========================================
def load_and_split_data(dataset_dir):
    filepaths = []
    labels = []
    
    # Read from both train and test to combine into a single pool
    for split in ['train', 'test']:
        split_dir = os.path.join(dataset_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        for class_name in os.listdir(split_dir):
            if class_name not in CLASSES:
                continue
            class_dir = os.path.join(split_dir, class_name)
            for file in os.listdir(class_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    filepaths.append(os.path.join(class_dir, file))
                    labels.append(class_name)
                    
    df = pd.DataFrame({'filepath': filepaths, 'label': labels})
    print(f"Total images found: {len(df)}")
    
    # Split: 70% Train, 30% Temp (Validation + Test)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['label'], random_state=RANDOM_STATE)
    
    # Split Temp: 50% Validation (15% total), 50% Test (15% total)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['label'], random_state=RANDOM_STATE)
    
    print(f"Train size: {len(train_df)} | Val size: {len(val_df)} | Test size: {len(test_df)}")
    
    return train_df, val_df, test_df

def get_class_weights(train_df):
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_df['label']),
        y=train_df['label']
    )
    class_indices = {class_name: idx for idx, class_name in enumerate(sorted(CLASSES))}
    class_weights_dict = {class_indices[cls]: weight for cls, weight in zip(np.unique(train_df['label']), class_weights)}
    return class_weights_dict

def create_generators(train_df, val_df, test_df, preprocess_func=None):
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_func,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    valid_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_func
    )

    train_gen = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='filepath',
        y_col='label',
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=RANDOM_STATE
    )

    val_gen = valid_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='filepath',
        y_col='label',
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    test_gen = valid_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='filepath',
        y_col='label',
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_gen, val_gen, test_gen

# ==========================================
# MODEL 1: VGG16
# ==========================================
def build_vgg16_model():
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    predictions = Dense(len(CLASSES), activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions, name="VGG16_TransferLearning")
    return model, base_model

def train_vgg16(train_gen, val_gen, class_weights):
    print("\n--- Training VGG16 Phase 1 (Frozen Base) ---")
    model, base_model = build_vgg16_model()
    
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_p1 = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
        ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy')
    ]
    
    history_p1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE_1,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1
    )
    
    print("\n--- Training VGG16 Phase 2 (Fine-Tuning) ---")
    # Unfreeze the last 3 convolution blocks (block5)
    base_model.trainable = True
    for layer in base_model.layers[:-4]: # Keep early layers frozen
        layer.trainable = False
        
    model.compile(
        optimizer=SGD(learning_rate=1e-4, momentum=0.9),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_p2 = [
        EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
        ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy')
    ]
    
    history_p2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE_2,
        class_weight=class_weights,
        callbacks=callbacks_p2,
        verbose=1
    )
    
    return model, history_p1, history_p2

# ==========================================
# MODEL 2: CUSTOM DEEP CNN
# ==========================================
def custom_cnn_preprocess(x):
    return x / 255.0

def build_custom_cnn():
    model = Sequential([
        Input(shape=(*IMAGE_SIZE, 3)),
        
        Conv2D(32, (3,3), padding='same', kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        tf.keras.layers.ReLU(),
        MaxPooling2D((2,2)),
        
        Conv2D(64, (3,3), padding='same', kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        tf.keras.layers.ReLU(),
        MaxPooling2D((2,2)),
        
        Conv2D(128, (3,3), padding='same', kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        tf.keras.layers.ReLU(),
        MaxPooling2D((2,2)),
        
        Conv2D(256, (3,3), padding='same', kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        tf.keras.layers.ReLU(),
        MaxPooling2D((2,2)),
        
        GlobalAveragePooling2D(),
        
        Dense(512, kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        tf.keras.layers.ReLU(),
        Dropout(0.5),
        
        Dense(256, kernel_initializer='he_normal', kernel_regularizer=l2(1e-4)),
        tf.keras.layers.ReLU(),
        Dropout(0.5),
        
        Dense(len(CLASSES), activation='softmax')
    ])
    return model

def train_custom_cnn(train_gen, val_gen, class_weights):
    print("\n--- Training Custom Deep CNN ---")
    model = build_custom_cnn()
    
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6),
        ModelCheckpoint("best_cnn_model.h5", save_best_only=True, monitor='val_accuracy')
    ]
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_CNN,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

# ==========================================
# EVALUATION & UTILS
# ==========================================
def evaluate_model(model, test_gen, name="Model"):
    print(f"\n--- Evaluating {name} ---")
    test_gen.reset()
    loss, accuracy = model.evaluate(test_gen, verbose=0)
    print(f"Test Accuracy ({name}): {accuracy * 100:.2f}%")
    
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes
    
    print(f"\nClassification Report ({name}):")
    print(classification_report(y_true, y_pred, target_names=test_gen.class_indices.keys()))
    
    plot_confusion_matrix(y_true, y_pred, test_gen.class_indices.keys(), f"{name}_confusion_matrix.png")
    return accuracy, y_pred_probs

def plot_confusion_matrix(y_true, y_pred, class_names, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_history(hist1, hist2=None, filename="training_history.png"):
    acc = hist1.history['accuracy']
    val_acc = hist1.history['val_accuracy']
    loss = hist1.history['loss']
    val_loss = hist1.history['val_loss']
    
    if hist2:
        acc += hist2.history['accuracy']
        val_acc += hist2.history['val_accuracy']
        loss += hist2.history['loss']
        val_loss += hist2.history['val_loss']
        
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Train Accuracy')
    plt.plot(val_acc, label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Train Loss')
    plt.plot(val_loss, label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# ==========================================
# MAIN ROUTINE
# ==========================================
if __name__ == "__main__":
    train_df, val_df, test_df = load_and_split_data(DATASET_DIR)
    
    if len(train_df) == 0:
        print("No data found! Check dataset path.")
        exit(1)
        
    class_weights = get_class_weights(train_df)
    
    # --- 1. Train VGG16 ---
    vgg_tr, vgg_val, vgg_test = create_generators(train_df, val_df, test_df, preprocess_func=vgg_preprocess)
    vgg_model, vgg_h1, vgg_h2 = train_vgg16(vgg_tr, vgg_val, class_weights)
    plot_history(vgg_h1, vgg_h2, "vgg16_history.png")
    vgg_acc, vgg_probs = evaluate_model(vgg_model, vgg_test, "VGG16")
    
    # --- 2. Evaluate if target met, else train CNN ---
    best_model_name = "VGG16"
    
    if vgg_acc < 0.70:
        print(f"\nVGG16 accuracy ({vgg_acc*100:.2f}%) below 70%. Training Custom CNN fallback...")
        cnn_tr, cnn_val, cnn_test = create_generators(train_df, val_df, test_df, preprocess_func=custom_cnn_preprocess)
        cnn_model, cnn_h = train_custom_cnn(cnn_tr, cnn_val, class_weights)
        plot_history(cnn_h, None, "cnn_history.png")
        cnn_acc, cnn_probs = evaluate_model(cnn_model, cnn_test, "Custom_CNN")
        
        # --- 3. Ensemble (Optional if both trained) ---
        print("\n--- Evaluating Ensemble ---")
        ensemble_probs = (vgg_probs + cnn_probs) / 2
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        y_true = cnn_test.classes
        ensemble_acc = accuracy_score(y_true, ensemble_preds)
        print(f"Ensemble Accuracy: {ensemble_acc*100:.2f}%")
        
        print(f"\nClassification Report (Ensemble):")
        print(classification_report(y_true, ensemble_preds, target_names=cnn_test.class_indices.keys()))
        plot_confusion_matrix(y_true, ensemble_preds, cnn_test.class_indices.keys(), "ensemble_confusion_matrix.png")
        
        if ensemble_acc > vgg_acc and ensemble_acc > cnn_acc:
            print("Ensemble performs best, but for backend simplicity we prioritize a single model if it meets the criteria.")
            best_acc = max(vgg_acc, cnn_acc)
            if vgg_acc >= cnn_acc:
                best_model_name = "VGG16"
            else:
                best_model_name = "CNN"
        else:
            if cnn_acc > vgg_acc:
                best_model_name = "CNN"
            else:
                best_model_name = "VGG16"
    else:
        print(f"\nVGG16 achieved target accuracy ({vgg_acc*100:.2f}%). CNN evaluation skipped.")
        
    print(f"\nFinal Selected Best Model Architecture: {best_model_name}")
    print(f"The best weights have been saved to {MODEL_SAVE_PATH} (if VGG16) or best_cnn_model.h5 (if CNN).")
