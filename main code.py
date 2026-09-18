import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
df=pd.read_csv('winequality_red.csv')
print(df)

print(df.isnull().sum())
print(df.duplicated().sum())
df=df.drop_duplicates()

print(df.duplicated().sum())

print(df['quality'])
print(df["quality"].value_counts())
df['quality']=df['quality'].replace({3:0,4:0,5:0,6:0,7:1,8:1,9:1})

print(df['quality'])

print(df['quality'].value_counts())

values=df['quality'].value_counts()
x_point=values.index
y_point=values
explode=[0,0.2]
plt.pie(y_point,labels=x_point,autopct='%1.1f%%',explode=explode)
plt.show()

x=df.drop('quality',axis=1)
y=df['quality']


from imblearn.over_sampling import SMOTE
sm=SMOTE(sampling_strategy='all',random_state=42)
x,y=sm.fit_resample(x,y)

values_new=y.value_counts()
x_point_new=values_new.index
y_point_new=values_new
explode=[0,0.2]
plt.pie(y_point_new,labels=x_point_new,autopct='%1.1f%%',explode=explode)
plt.show()


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.75,test_size=0.25,random_state=42,shuffle=True,stratify=y)
print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)

from sklearn.preprocessing import MinMaxScaler
mi=MinMaxScaler()
x_train_sc=mi.fit_transform(x_train)
print(x_train_sc)

x_test_sc=mi.transform(x_test)
print(x_test_sc)

pca=PCA(n_components=None)
x_train_pca=pca.fit_transform(x_train_sc)
x_test_pca=pca.transform(x_test_sc)
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

clf=RandomForestClassifier(n_estimators=100)
clf.fit(x_train_pca,y_train)

y_predict=clf.predict(x_test_pca)
print(y_predict)

from sklearn.metrics import accuracy_score,confusion_matrix
accuracy=accuracy_score(y_test,y_predict)
print(accuracy)



gb=GaussianNB()
gb.fit(x_train_sc,y_train)

y_predict_gb=gb.predict(x_test_sc)
print(y_predict_gb)

from sklearn.metrics import accuracy_score
accuracy_gb=accuracy_score(y_test,y_predict_gb)
print(accuracy_gb)

from sklearn.neighbors import KNeighborsClassifier
KNN=KNeighborsClassifier(n_neighbors=5)
KNN.fit(x_train_sc,y_train)
y_knn=KNN.predict(x_test_sc)
print(y_knn)

accuracy_knn=accuracy_score(y_test,y_knn)
print(accuracy_knn)

#decision tree
from sklearn.tree import DecisionTreeRegressor
dt=DecisionTreeClassifier(criterion="gini",max_depth=4,random_state=42)
dt.fit(x_train,y_train)
y_predict_dt=dt.predict(x_test)
print(y_predict_dt)

#accuracy
accuracy_dt=accuracy_score(y_test,y_predict_dt)
print(accuracy_dt)
cf=confusion_matrix(y_test,y_predict_dt)
print(cf)
print(cf)