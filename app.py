from flask import Flask,jsonify
from sklearn.cluster import KMeans
import pandas as pd
import joblib as jb


app=Flask(__name__)


data=pd.DataFrame([
["prasanth", 20, 450, 31],
["ramu", 4, 300, 0],
["suresh", 15, 380, 21],
["geetha", 25, 520, 8],
["arun", 8, 290, 1],
["priya", 30, 600, 12],
["vikram", 12, 410, 4],
["lakshmi", 18, 475, 6],
["raj", 6, 250, 0],
["anita", 22, 510, 7],
["manoj", 10, 330, 31],
["divya", 28, 580, 10],
["neha", 26, 540, 9],
["rahul", 14, 400, 5],
["swati", 19, 460, 41],
["karan", 7, 310, 1],
["megha", 30, 590, 11],
["tarun", 5, 270, 0],
["pooja", 24, 500, 8],
["nitin", 9, 340, 2],
["sonali", 27, 560, 101],
["rohit", 11, 390, 3],
["deepa", 21, 480, 7],
["ajay", 13, 420, 5],
["isha", 29, 570, 12],
["vivek", 6, 260, 0],
["meena", 17, 440, 6],
["gopal", 8, 300, 1],
["rani", 23, 490, 9],
["farhan", 16, 430, 4],
["tina", 25, 530, 8],
["sandeep", 10, 360, 2],
["asha", 30, 600, 12],
["dinesh", 12, 370, 3],
["kavya", 18, 470, 5],
["mohan", 7, 280, 0],
["nisha", 20, 500, 7],
["chetan", 14, 410, 4],
["radha", 22, 495, 6],
["sameer", 9, 330, 1],
["teena", 24, 520, 8],
["vijay", 5, 250, 0]
],columns=["name","order_per_month","avg_spend_on_order","couple_orders"])

x=data[["order_per_month","avg_spend_on_order","couple_orders"]]
model=KMeans(n_clusters=2)
model.fit(x)
jb.dump(model, 'kfc_customers.pkl')




@app.route('/predict',methods=["GET"])
def predict():
    model = jb.load('kfc_customers.pkl')
    data["clusters"]=model.fit_predict(x)
    loyal_customers=data[data["clusters"]==0]
    occasional_customers=data[data["clusters"]==1]
    count=data["clusters"].value_counts()
    return jsonify({"message":"here is the loyal and occasional customers","count":list(count),"loyal_customers":loyal_customers.to_dict(orient='records'),"occasional_customers":occasional_customers.to_dict(orient='records'),"labels":["loyal","occasional"]})

app.run(debug=True,host="localhost")

