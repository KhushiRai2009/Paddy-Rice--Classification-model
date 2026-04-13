from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
import numpy as np

'''
WorkFlow Design:
1.Clean the unwanted columns from the dataset
2.split the data into X and y
3.split the data into Train and Test
4.split the data into numerical and categorical columns
5.use Pipeline for numerical and categorical columns
6.use columns Transformer to fit our model
7.use SMOTE Technique and then PCA (for dimension Reductionality)
8.Return X_train,X_test,y_train,y_test

'''
def data_preprocessing(df):

    #1.Clean the unwanted columns from the dataset
    df=df.drop_duplicates()

    # Encode target to 0 and 1
    mapping={
        'CO_43': 0,
        'delux ponni': 1,
        'ponmani': 2
    }
    y= df['Variety'].map(mapping)
    
    #2.split the data into X and y
    X=df.drop(columns=[ 'Variety'])

    #3.split the data into Train and Test
    X_train,X_test,y_train,y_test=train_test_split(X,y,
                                                   test_size=0.3,
                                                   random_state=42)
    
    #4.split the data into numerical and categorical columns 
    numerical_col=X_train.select_dtypes(exclude="object").columns
    categorical_col=X_train.select_dtypes(include="object").columns

    #5.using Pipeline for numerical and categorical columns
    Numerical_Pipeline=Pipeline(steps=[
        ("Imputer",SimpleImputer(strategy="median")),
        ("Scaling",MinMaxScaler())
    ])

    Categorical_Pipeline=Pipeline(steps=[
        ("Imputer",SimpleImputer(strategy="most_frequent")),
        ("Encoder",OneHotEncoder(handle_unknown="ignore"))
    ])

    #6.use columns Transformer to fit our model
    preprocessor=ColumnTransformer(transformers=[
        ("Numerical_pipe",Numerical_Pipeline,numerical_col),
        ("Categorical_pipe",Categorical_Pipeline,categorical_col)
    ])

    X_train=preprocessor.fit_transform(X_train)
    X_test=preprocessor.transform(X_test)

    # Use SMOTE Technique
    sm=SMOTE()

    X_train,y_train=sm.fit_resample(X_train,y_train)

   # Use Truncated SVD for faster computation than PCA
    max_components = min(100, X_train.shape[1] - 1)

    svd_temp = TruncatedSVD(n_components=max_components, random_state=1)
    X_train_temp = svd_temp.fit_transform(X_train)

    cum_var = np.cumsum(svd_temp.explained_variance_ratio_)
    n_components_95 = np.argmax(cum_var >= 0.95) + 1

    SVD = TruncatedSVD(n_components=n_components_95, random_state=1)

    #X_train = SVD.fit_transform(X_train)
    #X_test = SVD.transform(X_test)



    print(f"Selected Components for 95% Variance:{n_components_95}")
    return X_train,X_test,y_train,y_test,preprocessor,SVD
