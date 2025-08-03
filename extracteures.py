from Description import glcm_rgb, haralick_feat, bit_feat, concatenation_rgb
import numpy as np
import pandas as pd
import os

dict_class = {'iris-setosa': 0, 'iris-versicolour': 1, 'iris-virginica': 2}


def extraire_et_sauvegarder(chemin_rep, descripteur_fn, nom_fichier_base):
    list_caracteristiques = []

    for root, _, files in os.walk(chemin_rep):
        for file in files:
            if file.lower().endswith(('.png', '.jpeg', '.jpg', '.bmp')):
                relative_path = os.path.relpath(os.path.join(root, file), chemin_rep)
                path = os.path.join(root, file)
                try:
                    caracteristique = descripteur_fn(path)
                    class_name = os.path.dirname(relative_path)
                    caracteristique = caracteristique + [dict_class[class_name], path]
                    list_caracteristiques.append(caracteristique)
                    print(f"Extrait : {relative_path}")
                except Exception as e:
                    print(f"Erreur avec {path} : {e}")


    array_signatures = np.array(list_caracteristiques)
    np.save(f'data/Signatures_{nom_fichier_base}.npy', array_signatures)

    df = pd.DataFrame(array_signatures)
    df.to_csv(f'data/Signatures_{nom_fichier_base}.csv', index=False)
    print(f"{nom_fichier_base} : {len(list_caracteristiques)} images traitées.")


if __name__ == '__main__':
    chemin_images = './data/Iris/'

    extraire_et_sauvegarder(chemin_images, glcm_rgb, 'glcm_rgb')
    extraire_et_sauvegarder(chemin_images, haralick_feat, 'haralick_rgb')
    extraire_et_sauvegarder(chemin_images, bit_feat, 'bit_rgb')
    extraire_et_sauvegarder(chemin_images, concatenation_rgb, 'concat_rgb')
    print("Extraction terminée.")