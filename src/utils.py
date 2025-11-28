import matplotlib.pyplot as plt
import os




def save_history_plots(history, output_dir):
    # Accuracy
    plt.figure(figsize=(10,4))
    plt.plot(history.history.get('accuracy', []), label='train_acc')
    plt.plot(history.history.get('val_accuracy', []), label='val_acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    acc_path = os.path.join(output_dir, 'accuracy.png')
    plt.savefig(acc_path)
    plt.close()


    # Loss
    plt.figure(figsize=(10,4))
    plt.plot(history.history.get('loss', []), label='train_loss')
    plt.plot(history.history.get('val_loss', []), label='val_loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    loss_path = os.path.join(output_dir, 'loss.png')
    plt.savefig(loss_path)
    plt.close()


    print(f"Saved plots: {acc_path}, {loss_path}")