from preprocess import preprocess_titanic
from train import train_and_submit

if __name__ == '__main__':
    print("Running...")
    preprocess_titanic()
    train_and_submit()
    print("All done.")