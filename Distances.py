from scipy.spatial import distance
import numpy as np

def manhattan(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=np.sum(np.abs(v1-v2))
    return dist

def euclidienne(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=np.sqrt(np.sum((v1-v2)**2))
    return dist

def chebyshev(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=np.max(np.abs(v1-v2))
    return dist

def canbera(v1,v2):
    v1=[float(x) for x in v1]
    v=[float(x) for x in v2]
    return distance.canberra(v1,v2)

def recherche_image_similaire(bdd_signatures, cara_requete, distance, K):
    liste_img_similaire = []

    for instance in bdd_signatures:
        cara, label, img_chemin = instance[:-2], instance[-2], instance[-1]

        # Sécurité : vérifier que les tailles correspondent
        if len(cara) != len(cara_requete):
            print(f"⚠️ Taille différente ignorée : {len(cara)} vs {len(cara_requete)} pour {img_chemin}")
            continue  # ignorer cette image

        # Calcul de la distance
        if distance == 'manhattan':
            dist = manhattan(cara, cara_requete)
        elif distance == 'euclidienne':
            dist = euclidienne(cara, cara_requete)
        elif distance == 'chebyshev':
            dist = chebyshev(cara, cara_requete)
        elif distance == 'canberra':
            dist = canbera(cara, cara_requete)
        else:
            raise ValueError(f"Distance inconnue : {distance}")

        liste_img_similaire.append((dist, img_chemin, label))

    liste_img_similaire.sort(key=lambda x: x[0])
    return liste_img_similaire[:K]


