"""
Train a CNN classifier for the Animals dataset.
Usage (example):
python src/train.py --data_dir ./data/Animals --epochs 50 --batch_size 32 --img_size 128
"""
import argparse
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from model import build_model
from utils import save_history_plots




def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset directory (train folders)")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--model_dir", type=str, default="./models")
    return parser.parse_args()




if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)


    IMG_HEIGHT = args.img_size
    IMG_WIDTH = args.img_size


    datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2)


    train_data = datagen.flow_from_directory(
        args.data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=args.batch_size,
        class_mode='categorical',
        subset='training')


    val_data = datagen.flow_from_directory(
        args.data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=args.batch_size,
        class_mode='categorical',
        subset='validation')


    model = build_model((IMG_HEIGHT, IMG_WIDTH, 3), train_data.num_classes)
    model.compile(optimizer=Adam(learning_rate=args.learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy'])


    checkpoint_path = os.path.join(args.model_dir, 'best_model.h5')
    checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    early = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)


    history = model.fit(
        train_data,
        epochs=args.epochs,
        validation_data=val_data,
        callbacks=[checkpoint, early])


# Save final model as well
final_path = os.path.join(args.model_dir, 'final_model.h5')
model.save(final_path)


# Evaluate
loss, acc = model.evaluate(val_data)
print(f"Validation loss: {loss:.4f}, acc: {acc:.4f}")


# Save training plots
save_history_plots(history, args.output_dir)


print(f"Models saved to: {args.model_dir}")
print(f"Plots and outputs saved to: {args.output_dir}")
