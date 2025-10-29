from gensim.models import Word2Vec #loading word2vec class
import pandas as pd
import numpy as np
from string import punctuation
from nltk.corpus import stopwords
import nltk
from nltk.stem import WordNetLemmatizer
import pickle
from nltk.stem import PorterStemmer
import os
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn import svm
import pickle
import joblib
from sklearn.ensemble import RandomForestClassifier
from keras.layers import Bidirectional, GRU, LSTM, Conv1D, MaxPooling1D, RepeatVector, BatchNormalization #loading GRU, bidriectional, lstm and CNN
from sklearn.model_selection import train_test_split
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.models import Sequential, Model, load_model
from keras.utils.np_utils import to_categorical
from keras.callbacks import ModelCheckpoint
from keras.layers import  MaxPooling2D
from keras.layers import Convolution2D
from keras.models import Sequential, Model
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn import metrics 
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import seaborn as sns

app = Flask(__name__)
app.secret_key = 'welcome'

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
ps = PorterStemmer()

def cleanText(doc):
    tokens = doc.split()
    table = str.maketrans('', '', punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word.isalpha()]
    tokens = [w for w in tokens if not w in stop_words]
    tokens = [word for word in tokens if len(word) > 1]
    tokens = [ps.stem(token) for token in tokens]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    tokens = ' '.join(tokens)
    return tokens

dataset = pd.read_csv("Dataset/stackoverflow.csv", nrows=10000)
dataset

def vectorize(sentence, model):
    words = sentence.split()
    words_vecs = [model.wv[word] for word in words if word in model.wv]
    if len(words_vecs) == 0:
        return np.zeros(100)
    words_vecs = np.array(words_vecs)
    return words_vecs.mean(axis=0)

if os.path.exists("model/vector.npy"):#if question already processed then load all the questions
    f = open('model/word2vec.pckl', 'rb')
    word2vec_model = pickle.load(f)
    f.close()
    X = np.load("model/vector.npy")
    Y = np.load("model/Y.npy")
else:
    X = []
    Y = []
    dataset = dataset.values
    for i in range(len(dataset)):#loop and read all questions from dataset
        question1 = str(dataset[i,0]).strip("\n").strip().lower()#read question 1 and 2 pair
        question2 = str(dataset[i, 1]).strip("\n").strip().lower()
        label = dataset[i,2]
        if len(question1) > 0 and len(question2) > 0:
            question1 = cleanText(question1)#clean questions
            question2 = cleanText(question2)
            name = 1 #get question class label as 0 or 1
            if label == 'isolate':
                name = 0
            elif label == 'duplicate':
                name = 1
            Y.append(name)
            question = question1.strip()+" "+question2.strip()#add qustion pairs
            X.append(question)
    sentences = [sentence.split() for sentence in X]
    word2vec_model = Word2Vec(sentences, sg=1, size=100, window=5, min_count=5)#convert questions into word2vec vector
    vector = np.array([vectorize(sentence, word2vec_model) for sentence in X])
    X = np.asarray(vector)
    f = open('model/word2vec.pckl', 'wb')
    pickle.dump(word2vec_model, f)
    f.close()
    np.save("model/vector", X)
    Y = np.asarray(Y)
    np.save("model/Y", Y) 
print("Question Text Converted to Word2Vec Embedding Vector")
print("Word2Vector = "+str(X))

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
print("Dataset Train & Test Split Details")
print("80% records used to train algorithms : "+str(X_train.shape[0]))
print("20% records used to test algorithms : "+str(X_test.shape[0]))
data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data


accuracy = []
precision = []
recall = []
fscore = []

y_train1 = to_categorical(y_train)
y_test1 = to_categorical(y_test)
X_train1 = np.reshape(X_train, (X_train.shape[0], 20, 5, 1))
X_test1 = np.reshape(X_test, (X_test.shape[0], 20, 5, 1))
extension_model = Sequential()
extension_model.add(Convolution2D(32, (1 , 1), input_shape = (X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation = 'relu'))
extension_model.add(MaxPooling2D(pool_size = (1, 1)))
extension_model.add(Convolution2D(32, (1, 1), activation = 'relu'))
extension_model.add(MaxPooling2D(pool_size = (1, 1)))
extension_model.add(Flatten())
extension_model.add(RepeatVector(3))
extension_model.add(Bidirectional(LSTM(64, activation = 'relu')))#==================adding BI-LSTM layer
extension_model.add(Dense(units = 256, activation = 'relu'))
extension_model.add(Dropout(0.3))
extension_model.add(Dense(units = y_train1.shape[1], activation = 'softmax'))
extension_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
if os.path.exists("model/extension_weights.hdf5") == False:
    model_check_point = ModelCheckpoint(filepath='model/extension_weights.hdf5', verbose = 1, save_best_only = True)
    hist = extension_model.fit(X_train1, y_train1, batch_size = 32, epochs = 25, validation_data=(X_test1, y_test1), callbacks=[model_check_point], verbose=1)
    f = open('model/extension_hist.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()
else:
    extension_model.load_weights("model/extension_weights.hdf5")
    predict = extension_model.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    target = np.argmax(y_test1, axis=1)


testData = pd.read_csv("Dataset/testData.csv")#load test questions
temp = testData.values
testData = testData.values
questions = []
labels = ['Isolate', 'Duplicate']
for i in range(len(testData)):#loop all question pairs
    question1 = cleanText(testData[i,0])#clean all questions
    question2 = cleanText(testData[i,1])
    question = question1.strip()+" "+question2.strip()
    questions.append(question)
testData = np.array([vectorize(sentence, word2vec_model) for sentence in questions])  #embedding text to numeric vector
testData = np.reshape(testData, (testData.shape[0], 20, 5, 1))
predict = extension_model.predict(testData)#apply extension to predict question type
for i in range(len(predict)):
    y_pred = np.argmax(predict[i])
    print("Test Question = "+str(temp[i]))
    print("Predicted Question Type ====> "+labels[y_pred])
    print()

            
@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index1():
    return render_template('index.html', msg='')

@app.route('/AdminLogin', methods=['GET', 'POST'])
def AdminLogin():
    return render_template('AdminLogin.html', msg='')

@app.route('/AdminLoginAction', methods=['GET', 'POST'])
def AdminLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('AdminScreen.html', msg="Welcome "+user)
        else:
            return render_template('AdminLogin.html', msg="Invalid login details")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():   
    if request.method == 'POST':
        file = request.files['t1']
        extension_model = load_model("model/extension_weights.hdf5")
        testData = pd.read_csv("Dataset/testData.csv")#load test questions
        temp = testData.values
        testData = testData.values
        questions = []
        labels = ['Isolate', 'Duplicate']
        for i in range(len(testData)):#loop all question pairs
            question1 = cleanText(testData[i,0])#clean all questions
            question2 = cleanText(testData[i,1])
            question = question1.strip()+" "+question2.strip()
            questions.append(question)
        testData = np.array([vectorize(sentence, word2vec_model) for sentence in questions])  #embedding text to numeric vector
        testData = np.reshape(testData, (testData.shape[0], 20, 5, 1))
        predict = extension_model.predict(testData)#apply extension to predict question type
        output = ""
        for i in range(len(predict)):
            y_pred = np.argmax(predict[i])
            output += "Test Question = "+str(temp[i])+"<br/>"
            output += "Predicted Question Type ====> "+labels[y_pred]+"<br/><br/>"
        return render_template('AdminScreen.html', msg=output)

if __name__ == '__main__':
    app.run()

