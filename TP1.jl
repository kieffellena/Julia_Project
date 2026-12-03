using MLDatasets, Flux, Random, Optimisers
# Objectif categorisation des images MNIST avec un CNN

Random.seed!(123)

# recuperation des donnees MNIST
train_data = MNIST(; split = :train)
test_data  = MNIST(; split = :test)

# reshape afin de mieux faire passer les images dans le CNN
trainX = Float32.(reshape(train_data.features, 28, 28, 1, :))
trainY = Flux.onehotbatch(train_data.targets, 0:9)

testX  = Float32.(reshape(test_data.features, 28, 28, 1, :))
testY  = Flux.onehotbatch(test_data.targets, 0:9)

train_loader = Flux.DataLoader((trainX, trainY), batchsize = 128, shuffle = true)
test_loader  = Flux.DataLoader((testX, testY), batchsize = 128)

# cnn avec des couches du TP d'apprentissage statistiques
# differentes couches de mon reseau de neurones
cnn = Chain(
    Conv((3, 3), 1 => 32, pad = SamePad(), relu),
    # max pooling pour reduire la taille de l'image
    MaxPool((2, 2)),
    Conv((3, 3), 32 => 32, pad = SamePad(), relu),
    Flux.flatten,
    Dense(14 * 14 * 32 => 128, relu),
    # softmax
    Dense(128 => 10)
)

# fonction de perte et optimisateur adam
loss_fn(m, x, y) = Flux.Losses.logitcrossentropy(m(x), y)
opt_state = Optimisers.setup(Optimisers.Adam(), cnn)

# fonction accuracy pour evaluer le modele sur test 
function accuracy(m, loader)
    correct = 0
    total = 0
    for (x, y) in loader
        preds = Flux.onecold(m(x), 0:9)
        truth = Flux.onecold(y, 0:9)
        correct += count(preds .== truth)
        total += length(truth)
    end
    return correct / total
end

# tester pour chaque epoch le modele sur le test set et afficher la precision
for epoch in 1:10
    # apprends sur les donnees apprentissage
    for (x, y) in train_loader
        loss, grads = Flux.withgradient(m -> loss_fn(m, x, y), cnn)
        Optimisers.update!(opt_state, cnn, grads[1])
    end
    # voir si c'est accurate la prediction sur les donnees test
    acc = accuracy(cnn, test_loader)
    println("Époque $epoch — Précision test : $(round(acc * 100, digits = 2)) %")
end

# Output : 
# Époque 1 — Précision test : 97.79 %
# Époque 2 — Précision test : 98.59 %
# ...
# Époque 10 — Précision test : 98.88 %
# La precision du test augmente avec le nombre d'epochs, ce qui montre que le modèle apprend à mieux classer les images MNIST au fil du temps.