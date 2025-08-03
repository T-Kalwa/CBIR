# pip install mahotas
# pip install bitdesc
# pip install scikit-image

import cv2
import numpy as np

from BiT import bio_taxo
from skimage.feature import graycomatrix,graycoprops
from mahotas.features import haralick

def glcm(chemin):
    data=cv2.imread(chemin,0) # Convertir l'image en NG
    co_occ=graycomatrix(data,[1],[np.pi/2],symmetric=False,normed=True)
    contrast=graycoprops(co_occ,'contrast')[0,0]
    dissimilarity=graycoprops(co_occ,'dissimilarity')[0,0]
    homogeneity=graycoprops(co_occ,'homogeneity')[0,0]
    energy=graycoprops(co_occ,'energy')[0,0]
    correlation=graycoprops(co_occ,'correlation')[0,0]
    ASM=graycoprops(co_occ,'ASM')[0,0]
    features=[contrast,dissimilarity,homogeneity,energy,correlation,ASM]
    features=[float(x) for x in features]
    return features

def haralick_feat(chemin):
    data=cv2.imread(chemin,0) # Convertir l'image en NG
    features=haralick(data).mean(0).tolist()
    features=[float(x) for x in features]
    return features

def bit_feat(chemin):
    data=cv2.imread(chemin,0) # Convertir l'image en NG
    features=bio_taxo(data)
    features=[float(x) for x in features]
    return features

def concatenation(chemin):
    return glcm(chemin)+haralick_feat(chemin)+bit_feat(chemin)


#------------------------ Descripteurs RGB--------------------------



def glcm_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    liste_cara=[]
    for i in range(3):
        canal=data[:,:,i]
        co_occ=graycomatrix(canal,[1],[np.pi/2],symmetric=False,normed=True)
        contrast=graycoprops(co_occ,'contrast')[0,0]
        dissimilarity=graycoprops(co_occ,'dissimilarity')[0,0]
        homogeneity=graycoprops(co_occ,'homogeneity')[0,0]
        energy=graycoprops(co_occ,'energy')[0,0]
        correlation=graycoprops(co_occ,'correlation')[0,0]
        ASM=graycoprops(co_occ,'ASM')[0,0]
        features=[contrast,dissimilarity,homogeneity,energy,correlation,ASM]
        features=[float(x) for x in features]
        liste_cara.extend(features)
    return liste_cara

def haralick_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    liste_cara=[]
    for i in range(3):
        canal=data[:,:,i]
        features=haralick(canal).mean(0).tolist()
        features=[float(x) for x in features]
        liste_cara.extend(features)
    return liste_cara

def bit_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    liste_cara=[]
    for i in range(3):
        canal=data[:,:,i]
        features=bio_taxo(canal)
        features=[float(x) for x in features]
        liste_cara.extend(features)
    return liste_cara

def concatenation_rgb(chemin):
    return glcm_rgb(chemin)+haralick_rgb(chemin)+bit_rgb(chemin)

