from PIL import Image
import numpy as np
import tensorflow as tf
import scipy.special

model = tf.keras.models.load_model("bloodgroup/models/vggbest_model.h5")
classes = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']

def predict_file(path):
    img = Image.open(path).convert("RGB").resize((256,256))
    arr = np.array(img).astype("float32")/255.0
    arr = np.expand_dims(arr, axis=0)
    result = model.predict(arr)
    probs = scipy.special.softmax(result, axis=1)
    print("File:", path)
    print("Raw:", result)
    print("Softmax:", probs)
    print("Predicted:", classes[int(np.argmax(probs, axis=1)[0])])
    print()

predict_file("test_images/104__M_Right_little_finger.bmp")
predict_file("test_images/116__M_Right_middle_finger.bmp")
predict_file("test_images/105__M_Right_ring_finger.bmp") 
