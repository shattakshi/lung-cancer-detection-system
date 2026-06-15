from import_libraries import *
from load_data import path, classes
from config import IMG_SIZE, SPLIT

def preprocess_data():
    X = []  # Fix 1: moved inside function
    Y = []

    for i, cat in enumerate(classes):

        images = glob(f'{path}/{cat}/*.jpeg')

        for image in images:

            img = cv2.imread(image)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Fix 2: BGR to RGB

            img = cv2.resize(
                img,
                (IMG_SIZE, IMG_SIZE)
            )

            X.append(img)

            Y.append(i)

    X_array = np.asarray(X, dtype=np.float32) / 255.0 # Fix 3: normalize pixels

    Y_array = pd.get_dummies(Y).values

    X_train, X_val, Y_train, Y_val = train_test_split(
        X_array,
        Y_array,
        test_size=SPLIT,
        random_state=2022
    )

    print(X_train.shape, X_val.shape)

    return X_train, X_val, Y_train, Y_val