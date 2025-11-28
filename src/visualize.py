"""
Load saved model and show some sample predictions.
"""
import argparse
import random
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt




def main(model_path, data_dir, img_size=128, n_samples=5):
    model = load_model(model_path)
    # gather filepaths
    import os
    filepaths = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                filepaths.append(os.path.join(root, f))


    class_names = sorted(next(os.walk(data_dir))[1])


    for _ in range(n_samples):
        fp = random.choice(filepaths)
        img = image.load_img(fp, target_size=(img_size, img_size))
        arr = image.img_to_array(img) / 255.0
        pred = model.predict(np.expand_dims(arr, axis=0))
        label = class_names[np.argmax(pred)]


    plt.imshow(image.load_img(fp))
    plt.title(f"Pred: {label}")
    plt.axis('off')
    plt.show()




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--n_samples', type=int, default=3)
    args = parser.parse_args()
    main(args.model_path, args.data_dir, args.img_size, args.n_samples)