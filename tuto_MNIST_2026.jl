using MLJ
using Flux
import MLJFlux
import MLUtils
import MLJIteration # for `skip`
using StableRNGs

stable_rng() = StableRNG(123)

using Plots
gr(size=(600, 300*(sqrt(5)-1)));


#Basic training

import MLDatasets: MNIST

ENV["DATADEPS_ALWAYS_ACCEPT"] = true
#images, labels = MNIST(split=:train)[:];
train_data = MNIST(; split = :train)
test_data  = MNIST(; split = :test)

train_images, train_labels = train_data[:]
test_images, test_labels = test_data[:]


#On lui assigne le scientific type qui permet à l'objet d'être interprété comme un multiclasse
#labels = coerce(labels, Multiclass);
#images = coerce(images, GrayImage);

train_labels = coerce(train_labels, Multiclass)
test_labels = coerce(test_labels, Multiclass)

train_images = coerce(train_images, GrayImage)
test_images = coerce(test_images, GrayImage)



#Vérification du type scientifique
#@assert scitype(images) <: AbstractVector{<:Image}
#@assert scitype(labels) <: AbstractVector{<:Finite}

#Affichage d'une image
#images[10001]

#Construction d'un objet qui permet d'indiquer au futur réseau de neurone les paramètres de mes entrées
import MLJFlux
struct MyConvBuilder
    filter_size::Int
    channels1::Int
    channels2::Int
    channels3::Int
end

# on crée une fonction qui se sert du conv builder pour récupérer les paramètres de mes entrées et qui va construire le'architecture du CNN
# en alternant des couche de convoilution et de pooling ce qui est classique pour un réseau de neurone convolutif.
# Les couches de max pooling et de convolution servent à extraire les features des entrées.
function MLJFlux.build(b::MyConvBuilder, rng, n_in, n_out, n_channels)
    k, c1, c2, c3 = b.filter_size, b.channels1, b.channels2, b.channels3
    mod(k, 2) == 1 || error("`filter_size` must be odd. ")
    p = div(k - 1, 2) # padding to preserve image size
    init = Flux.glorot_uniform(rng)
    front = Chain(
        Conv((k, k), n_channels => c1, pad=(p, p), relu, init=init),
        MaxPool((2, 2)),
        Conv((k, k), c1 => c2, pad=(p, p), relu, init=init),
        MaxPool((2, 2)),
        Conv((k, k), c2 => c3, pad=(p, p), relu, init=init),
        MaxPool((2 ,2)),
        MLUtils.flatten)
    d = Flux.outputsize(front, (n_in..., n_channels, 1)) |> first
    return Chain(front, Dense(d, n_out, init=init)) #ajoute une couche dense qui permet de transformer les features en prédictions. 
    #. Normalement cette étape se fait avec une fonction softmax mais dans MLJFlux, le nombre de classe est simplement déterminée par le nombre de sortie (n_out).
end # à ce stade j'ai expliqué à MLJFlux comment construire mon CNN

ImageClassifier = @load ImageClassifier pkg=MLJFlux
clf = ImageClassifier(
    builder=MyConvBuilder(3, 16, 32, 32),
    batch_size=50,
    epochs=10,
    rng=stable_rng(),
) # ici je transmets mon architecture à ImageClassifier

# Pour des raisons de temps de calcul, on va utiliser seulement une petite partie du dataset MNIST
#train = 1:500
#test = 501:1000

# Construction du modèle avec les données dans une machine MLJ
#mach = machine(clf, images, labels);
mach = machine(clf, train_images, train_labels);

# On entraîne sur 10 epochs pour les 500 premières images
#fit!(mach, rows=train, verbosity=2);
fit!(mach, verbosity=2)
# On voit que la fonction de perte réduit par 10


# Évaluation sur le test
#predicted_labels = predict(mach, rows=test);
predicted_labels = predict(mach, test_images)
#cross_entropy(predicted_labels, labels[test])
cross_entropy(predicted_labels, test_labels)

# Accuracy
accuracy = mean(mode.(predicted_labels) .== test_labels)
println("Accuracy : ", round(accuracy * 100, digits=2), "%")