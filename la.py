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

df=pd.read_csv("la.csv")

print("The number of columns in dataset is  : " , df.shape[1])
unique=df["text"].nunique()
print("The no of unique tweets are : " , unique)
print("The column names are : " , df.columns.tolist())

#Graph

value = df["label"].value_counts()

plt.figure(figsize=(8,6))
plt.bar(value.index,value.values,color=["skyblue" , "lightgreen" , "salmon"])

plt.title("Stance detection graph for Legalisation of Abortion : " , fontsize="14")
plt.xlabel("Label -> " , fontsize="12")
plt.ylabel("No of tweets -> " , fontsize="12")

for i,count in enumerate(value.values):
    plt.text(i,count+2,str(count),fontsize="10")

plt.show()


# Sentiment score given by Vader

sentiment = SentimentIntensityAnalyzer()
df["Sentiment Score"]=df["text"].apply(lambda text: sentiment.polarity_scores(text)["compound"])

print("\n The sentiment score of each tweet : \n")
print(df[["text" , "Sentiment Score"]].head())

score=df.groupby("label")["Sentiment Score"].mean()

print("\nThe average of sentiment score of each label : \n")
print(score)

# Number of Adjectives

def adjapp(text):
    word=word_tokenize(text)
    tags=pos_tag(word)
    
    count=sum(1 for word,tag in tags if tag in ["JJ","JJR","JJS"])
    
    return count

df["Adjective number"]=df["text"].apply(adjapp)

print("\nThe number of adjectives per tweet : \n")
print(df[["text","Adjective number"]].head())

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


# Parse Tree Length

def Tree_len(text):
    doc=nlp(text)
    tree_l=sum(1 for token in doc if token.dep_!="ROOT")
    return tree_l
    

df["Tree Length"]=df["text"].apply(Tree_len)
print(df[["text","Tree Length"]].head())

# Readability Score

def Read(text):
    return textstat.flesch_reading_ease(text)

df["Readability"]=df["text"].apply(Read)
print(df[["text","Readability"]].head())

# No of Words after removing Stopwards

def stop_words(text):
    word=word_tokenize(text)
    stopword=set(stopwords.words("english"))
    mainword=[w for w in word if w.isalpha() and w.lower() not in stopword]
    return len(mainword)
    
df["MainWords"]=df["text"].apply(stop_words)
print(df[["text","MainWords"]].head())

df.to_csv("LegalisationofAbortion.csv",index=False)

