import pandas as pd
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from nltk import word_tokenize,pos_tag
from nltk.corpus import wordnet , sentiwordnet as swn
import spacy
import textstat
from nltk.corpus import stopwords

nlp=spacy.load("en_core_web_sm")

df = pd.read_csv("biden_stance_test_public.csv")

print("The shape of dataset is : " , df.shape)
print("The no of rows of rows of dataset is : ", df.shape[0])
print("The no of columns of dataset is : " , df.shape[1])
unique = df["tweet_id"].nunique()
print("The no of unique tweets are : " , unique)
print("Name of columns are : " , df.columns.tolist())


# Graph
unique = df["tweet_id"].nunique()
print("The no of unique tweets are : " , unique)
print("The no of columns of dataset is : " , df.shape[1])
print("Name of columns are : " , df.columns.tolist())

label = df["label"].value_counts()

plt.figure(figsize=(8,6))
plt.bar(label.index,label.values,color=["skyblue" , "lightgreen" , "salmon"])

plt.title("Stance detection of Biden tweets  " , fontsize="14")
plt.xlabel("Stance Level" , fontsize="12")
plt.ylabel("No of tweets" , fontsize="12")

#Display numbers above bars
for i,count in enumerate(label.values):
    plt.text(i , count+2 , str(count) , fontsize="10")

plt.show()

# Sentiment Analysis using Vader
sentiment=SentimentIntensityAnalyzer()
df["Sentimentscore"]=df["text"].apply(lambda text: sentiment.polarity_scores(str(text))["compound"])
print(df[["text","Sentimentscore"]].head())


avg_sentiment=df.groupby("label")["Sentimentscore"].mean()

print("\nAvg Sentiment Score of each label is : ")
print(avg_sentiment)

# Number of Adjectives
def countadj(word):
    
    token = word_tokenize(word)
    tags=pos_tag(token)
    count=sum(1 for word,tag in tags if tag in ["JJ","JJR","JJS"])
    return count
    
    

df["Adjective_count"]=df["text"].apply(countadj)

print(df[["text","Adjective_count"]].head())

# Maximum Positive and Negative Score

def word_net(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return None
    

def max_pos(text):
    token=word_tokenize(text)
    tag=pos_tag(token)
    max_posi=0.0
    
    for i,val in tag:
        word=word_net(val)
        if word:
            synsets=list(swn.senti_synsets(i,word))
            if synsets:
                word_max=max(s.pos_score() for s in synsets)
                if word_max>max_posi:
                    max_posi=word_max
                   
    return max_posi    

def max_neg(text):
    token=word_tokenize(text)
    tag=pos_tag(token)
    max_negi=0.0
    
    for i,val in tag:
        word=word_net(val)
        if word:
            synsets=list(swn.senti_synsets(i,word))
            if synsets:
                word_max=max(s.neg_score() for s in synsets)
                if word_max>max_negi:
                    max_negi=word_max
                  
    return max_negi            
    
df["Maximum Positive"]=df["text"].apply(max_pos)
df["Maximum Negative"]=df["text"].apply(max_neg)
print("\nSample of text with max positive lexicon score:\n")
print(df[["text", "Maximum Positive","Maximum Negative"]].head())


#Dependency Parse Tree Length

def dep_graph(text):
    doc=nlp(text)
    
    tree_length=sum(1 for token in doc if token.dep_!="ROOT")
    
    return tree_length

df["Tree Length"]=df["text"].apply(dep_graph)

print(df[["text","Tree Length"]].head())

#Readability Score

def read(text):
    return textstat.flesch_reading_ease(text)

df["Readability Score"]=df["text"].apply(read)

print("\nThe Readability Score of each tweet is : ")
print(df[["text","Readability Score"]].head())

#No of Words after removing stopwords

def stop_words(text):
    
    words=word_tokenize(text)
    stop_words=set(stopwords.words('english'))
    filterwords=[w for w in words if w.isalpha() and w.lower() not in stop_words]
    
    return len(filterwords)
    
    

df["Main Words"]=df["text"].apply(stop_words)

print("\nNumber of words after removing stopwords : ")
print(df[["text","Main Words"]].head()) 

df.to_csv("Biden.csv",index=False)