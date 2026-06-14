import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# ------------------------------------

st.set_page_config(
    page_title="LSTM Sentiment Analysis",
    layout="wide"
)

os.makedirs(
    "dataset",
    exist_ok=True
)

os.makedirs(
    "models",
    exist_ok=True
)

# ------------------------------------
# SESSION
# ------------------------------------

defaults = {
    "trained": False,
    "model": None,
    "history": None
}

for k,v in defaults.items():

    if k not in st.session_state:
        st.session_state[k]=v

# ------------------------------------
# DATASET
# ------------------------------------

@st.cache_data
def load_dataset():

    tf.keras.utils.get_file(

        fname="imdb.npz",

        origin=
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz",

        cache_dir=".",

        cache_subdir="dataset"
    )

    (
        X_train,
        y_train
    ),(
        X_test,
        y_test
    )=tf.keras.datasets.imdb.load_data(
        num_words=10000
    )

    return (
        X_train,
        y_train,
        X_test,
        y_test
    )

(
X_train,
y_train,
X_test,
y_test

)=load_dataset()

MAX_LEN=250

X_train=tf.keras.preprocessing.sequence.pad_sequences(
    X_train,
    maxlen=MAX_LEN
)

X_test=tf.keras.preprocessing.sequence.pad_sequences(
    X_test,
    maxlen=MAX_LEN
)

# ------------------------------------
# SIDEBAR
# ------------------------------------

st.sidebar.title(
    "LSTM Settings"
)

epochs=st.sidebar.slider(
    "Epochs",
    5,
    30,
    10
)

batch=st.sidebar.slider(
    "Batch Size",
    16,
    128,
    32
)

embedding=st.sidebar.slider(
    "Embedding",
    32,
    256,
    128
)

units=st.sidebar.slider(
    "LSTM Units",
    32,
    256,
    128
)

drop=st.sidebar.slider(
    "Dropout",
    0.0,
    0.5,
    0.2
)

train=st.sidebar.button(
    "Train"
)

# ------------------------------------

tab1,tab2,tab3,tab4,tab5=st.tabs([

"Dataset",
"Training",
"Visualizations",
"Prediction",
"Summary"

])

# ------------------------------------
# DATASET
# ------------------------------------

with tab1:

    st.header(
        "IMDB Dataset"
    )

    st.metric(
        "Train",
        len(X_train)
    )

    st.metric(
        "Test",
        len(X_test)
    )

    st.write(
        X_train[0][:100]
    )

# ------------------------------------
# TRAIN
# ------------------------------------

with tab2:

    if train:

        model=tf.keras.Sequential([

            tf.keras.layers.Embedding(
                10000,
                embedding
            ),

            tf.keras.layers.LSTM(
                units,
                return_sequences=True
            ),

            tf.keras.layers.Dropout(
                drop
            ),

            tf.keras.layers.LSTM(
                units//2
            ),

            tf.keras.layers.Dense(
                64,
                activation="relu"
            ),

            tf.keras.layers.Dense(
                1,
                activation="sigmoid"
            )

        ])

        model.compile(

            optimizer="adam",

            loss=
            "binary_crossentropy",

            metrics=[
                "accuracy"
            ]

        )

        prog=st.progress(0)

        ep=st.empty()

        class Progress(
            tf.keras.callbacks.Callback
        ):

            def on_epoch_end(
                self,
                epoch,
                logs=None
            ):

                prog.progress(
                    (
                        epoch+1
                    )
                    /epochs
                )

                ep.metric(

                    "Epoch",

                    f"{epoch+1}/{epochs}"

                )

        history=model.fit(

            X_train,
            y_train,

            validation_split=0.2,

            epochs=epochs,

            batch_size=batch,

            callbacks=[
                Progress()
            ]

        )

        model.save(
            "models/lstm.keras"
        )

        st.session_state.model=model
        st.session_state.history=history
        st.session_state.trained=True

        st.success(
            "Training Complete"
        )

# ------------------------------------
# VISUALIZE
# ------------------------------------

with tab3:

    if st.session_state.history:

        h=(
            st.session_state
            .history
            .history
        )

        fig=plt.figure()

        plt.plot(
            h["accuracy"]
        )

        plt.plot(
            h["val_accuracy"]
        )

        plt.title(
            "Accuracy"
        )

        st.pyplot(fig)

        fig=plt.figure()

        plt.plot(
            h["loss"]
        )

        plt.plot(
            h["val_loss"]
        )

        plt.title(
            "Loss"
        )

        st.pyplot(fig)

# ------------------------------------
# PREDICT
# ------------------------------------

with tab4:

    if st.session_state.trained:

        review=st.text_area(
            "Review"
        )

        if st.button(
            "Predict"
        ):

            index=(
                tf.keras.datasets
                .imdb
                .get_word_index()
            )

            seq=[]

            for w in review.lower().split():

                seq.append(
                    index.get(
                        w,
                        2
                    )
                )

            seq=tf.keras.preprocessing.sequence.pad_sequences(

                [seq],

                maxlen=MAX_LEN

            )

            p=(
                st.session_state
                .model
                .predict(
                    seq
                )[0][0]
            )

            st.progress(
                float(p)
            )

            if p>0.5:

                st.success(
                    "Positive"
                )

            else:

                st.error(
                    "Negative"
                )

# ------------------------------------
# SUMMARY
# ------------------------------------

with tab5:

    if st.session_state.trained:

        st.metric(

            "Final Accuracy",

            round(

                st.session_state
                .history
                .history[
                    "val_accuracy"
                ][-1]*100,

                2

            )

        )

        st.metric(
            "Epochs",
            epochs
        )