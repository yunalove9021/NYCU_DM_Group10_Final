import pandas as pd
import pickle
import spacy
from tqdm import tqdm
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import os
nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer("dmis-lab/UltraBERT-Embed-150M", model_kwargs={"dtype": "float16"} )
data_dir = './data/'

import html, re

KEEP = {"not","no","never","nor","nothing","nobody","none",
        "so","very","really","too","just","totally","absolutely","such","quite",
        "but","yet","always","well","sure","oh"}
NEG = {"n't", "n’t"}

def lem(t):
    return "not" if t.lower_ in NEG else t.lemma_.lower()

def normalize(s):
    s = html.unescape(s)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#(\w+)", r"\1", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()

def embedding_trans(df, model, file_name):
    texts = df["tweet"].astype(str).tolist()
    ids = list(df['Id'])
    print(fr"{file_name}_embedding....")
    embeddings = model.encode(texts)
    emb_df = pd.DataFrame()
    emb_df['Id'] = ids
    emb_df['Embedding'] = embeddings.tolist()
    return emb_df

def process_doc(df, batch_size = 128):
    df = df.dropna(subset=['tweet'])
    Ids = range(0, len(df))
    df.insert(0, 'Id', Ids)
    texts = df["tweet"].astype(str).map(normalize).tolist()
    docs = nlp.pipe(texts, batch_size = batch_size)
    zip_pd = zip(list(df['Id']),docs)
    data_list = []
    for id, doc in tqdm(zip_pd):
        tokens = [token.text for token in doc if not token.is_space]
        words = [token for token in doc if token.is_alpha or token.lower_ in NEG]
        lemmas = [lem(token) for token in words]
        filtered_lemmas = [lem(token) for token in words if not token.is_stop or lem(token) in KEEP]
        filtered_pos = [token.pos_ for token in words if not token.is_stop or lem(token) in KEEP]
        dic = {
        "Id": id,
        "tokens": tokens,
        "word_count": len(words),
        "lemmas": lemmas,
        "filtered_tokens": filtered_lemmas,
        "filtered_pos": filtered_pos,
        "filtered_sentence": " ".join(filtered_lemmas),
        "filtered_word_count": len(filtered_lemmas),
        "removed_stopword_count": (len(words) - len(filtered_lemmas))
        }
        data_list.append(dic)
    df_pre = pd.DataFrame(data_list)
    df = pd.merge(df, df_pre, how = 'left', on = 'Id')
    return df

def tfidf_train(df):
    tfidf = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 1),
        lowercase=True,
        dtype="float32"
    )
    tfidf_train = tfidf.fit_transform(list(df['filtered_sentence']))
    feature_names = tfidf.get_feature_names_out()
    joblib.dump(tfidf, "./data/tfidf/tfidf_vectorizer.joblib")
    joblib.dump(feature_names, "./data/tfidf/feature_names.joblib")
    train_tfidf_df = pd.DataFrame.sparse.from_spmatrix( tfidf_train, index=df.index, columns=feature_names)
    train_tfidf_df.insert(0, 'Id', df.index)
    return train_tfidf_df

def tfidf_test(df):
    tfidf = joblib.load("./data/tfidf/tfidf_vectorizer.joblib")
    feature_names = joblib.load("./data/tfidf/feature_names.joblib")
    tfidf_test = tfidf.transform(list(df["filtered_sentence"]))
    test_tfidf_df = pd.DataFrame.sparse.from_spmatrix( tfidf_test, index=df.index, columns=feature_names)
    test_tfidf_df.insert(0, 'Id', df.index)
    return test_tfidf_df

def train_process(df, file_name):
    file_name = file_name.replace('.csv', '')
    df = df.dropna(subset=['tweet'])
    key = df['tweet'].str.strip()
    conflict = df.groupby(key)['sarcastic'].transform('nunique') > 1
    df = df[~conflict]
    df = df[~df['tweet'].str.strip().duplicated()]
    df = process_doc(df, batch_size = 128)
    train_tfidf_df = tfidf_train(df)
    df.to_csv(data_dir+f'{file_name}_after_preprocess.csv')
    with open(data_dir+'features/tfidf/'+fr'{file_name}_tfidf_df.pickle', 'wb') as f:
        pickle.dump(train_tfidf_df, f, pickle.HIGHEST_PROTOCOL)
    emb_df =  embedding_trans(df, model, file_name)
    with open(data_dir+'features/embedding/'+fr'{file_name}_embedding.pickle', 'wb') as f:
        pickle.dump(emb_df, f, pickle.HIGHEST_PROTOCOL)
    return None

def test_process(df, file_name):
    file_name = file_name.replace('.csv', '')
    df = process_doc(df, batch_size = 128)
    train_tfidf_df = tfidf_test(df)
    df.to_csv(data_dir+f'{file_name}_after_preprocess.csv')
    with open(data_dir+'features/tfidf/'+fr'{file_name}_tfidf_df.pickle', 'wb') as f:
        pickle.dump(train_tfidf_df, f, pickle.HIGHEST_PROTOCOL)
    #emb_df =  embedding_trans(df, model, file_name)
    #with open(data_dir+'features/embedding/'+fr'{file_name}_embedding.pickle', 'wb') as f:
    #    pickle.dump(emb_df, f, pickle.HIGHEST_PROTOCOL)
    return None

def main():
    train_path = './data/iSarcasmEval-main/train/'
    test_path = './data/iSarcasmEval-main/test/'
    train_files = os.listdir(train_path)
    test_files = os.listdir(test_path)
    for file in train_files:
        if 'En' in file:
            df = pd.read_csv(train_path+file, index_col = 0)
            train_process(df, file)
    for file in test_files:
        if 'En' in file:
            df = pd.read_csv(test_path+file)
            df = df.rename(columns={"text": "tweet"})
            df = df.rename(columns={"text_0": "tweet"})
            test_process(df, file)
    return None
if __name__ == "__main__":
    main()