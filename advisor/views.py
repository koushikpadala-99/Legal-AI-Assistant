from django.shortcuts import render
import os,pickle
from django.conf import settings
import pandas as pd
# Create your views here.

model_path = os.path.join(settings.BASE_DIR,"legal_models")
dataset_path=os.path.join(settings.BASE_DIR,"datasets")

vectorizer=pickle.load(open(os.path.join(model_path,"tfidf_vectorizer.pkl"),"rb"))
model=pickle.load(open(os.path.join(model_path,"legal_model.pkl"),"rb"))

dataset=pd.read_csv(os.path.join(dataset_path,"legal_reference_dataset_filled.csv"))


def home(request):
    print("HOME result!")
    output=None
    if request.method == "POST":
        t_input=request.POST.get("message")
        print("user input:",repr(t_input))
        tfidf_input=vectorizer.transform([t_input])
        prediction=model.predict(tfidf_input)[0]
        result_list=dataset[dataset["section"]==prediction]
        if not result_list.empty:
            row=result_list.iloc[0]
            output={
                "case_type":row["case_type"],
                "act_name":row["act_name"],
                "section_title":row["section_title"],
                "r_steps":row["recommended_steps"],
            }
            print("yes it is showing")
    return render(request,"index.html",{"output":output})


