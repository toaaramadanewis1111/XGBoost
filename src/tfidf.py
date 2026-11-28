from sklearn.feature_extraction.text import TfidfVectorizer
from loaddata import X_train, y_train, X_test, y_test ,x_g1train ,y_g1train
vectorizer = TfidfVectorizer()
x_traintfidf= vectorizer.fit_transform(X_train)
x_testtfidf = vectorizer.transform(X_test)
x_g1tfidf =vectorizer.transform(x_g1train)
