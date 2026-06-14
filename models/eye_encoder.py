import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential

from tensorflow.keras.layers import (

    Input,

    Conv2D,

    MaxPooling2D,

    GlobalAveragePooling2D,

    Dense,

    Dropout

)

def build_eye_encoder():

    

    model = Sequential([

        

        Input(shape = (64, 64, 1)),

        

        Conv2D(

            filters = 32,

            kernel_size = (3,3),

            activation = 'relu',

        ),

        

        MaxPooling2D(pool_size = (2,2)),

        

        Conv2D(

            filters = 64,

            kernel_size = (3,3),

            activation = 'relu',

            padding = 'same'

        ),

        

        MaxPooling2D(pool_size = (2,2)),

        

        GlobalAveragePooling2D(),

        

        Dense(

            128,

            activation = 'relu',

            name = "embedding"

        ),

        

        Dropout(0.3),

        

        Dense(

            2,

            activation = 'softmax'

        )

        

    ])

    

    return model