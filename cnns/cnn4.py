#cnn cu 3 straturi liniare, 4 convolutionale

import torch #biblioteca principala pytorch
import torch.nn as nn #pt constructia retelei
import torch.optim as optim #algoritmi optimizare
from torchvision import datasets, transforms #procesare imagini
from torch.utils.data import DataLoader, random_split, Dataset,Subset #gestionare seturi de date
import matplotlib.pyplot as plt #grafice
import numpy as np #operatii matematice cu vectori numpy
import seaborn as sns #vizualizare date statistice
from sklearn.metrics import confusion_matrix #evaluare performanta
from collections import Counter #numararea exemplelor pe clase
import time
import json


#conectare la google drive
from google.colab import drive
drive.mount('/content/drive')


#selectare gpu daca este disponibil
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

#transformari antrenare
train_transforms = transforms.Compose([
    transforms.Resize(256),              #resize la 256x256
    transforms.CenterCrop(224),          #crop la 224x224
    transforms.RandomHorizontalFlip(),   #flip orizontal aleator
    transforms.ToTensor(),               #conversie in tensor
    transforms.Normalize([0.485, 0.456, 0.406], #normalizare cu valori standard
                         [0.229, 0.224, 0.225])
])

#transformari pentruvalidare si test
val_test_transforms = transforms.Compose([
    transforms.Resize(256),      #resize la 256x256
    transforms.CenterCrop(224),  #crop la 224x224
    transforms.ToTensor(),       #conversie in tensor
    transforms.Normalize([0.485, 0.456, 0.406], #normalizare cu valori standard
                         [0.229, 0.224, 0.225])
])

#!unzip -q /content/data.zip -d /content/dataset_local

#gestionare date
data_dir = '/content/dataset_local/data'

full_dataset_train = datasets.ImageFolder(data_dir, transform=train_transforms)
full_dataset_val_test = datasets.ImageFolder(data_dir, transform=val_test_transforms)

#calcul ponderi pt clase
class_counts = Counter(full_dataset_train.targets) #dictionar in care cheia e clasa si valoarea e nr de imagini din clasa
total = sum(class_counts.values()) #nr total de imagini din dataset
class_weights = [total/class_counts[i] for i in range(len(class_counts))]#ponderea pt fiecare clasa
class_weights = torch.tensor(class_weights).float().to(device) #transforma lista de nr in tensor si il trimite pe gpu

#impartire dataset
train_size = int(0.7 * len(full_dataset_train))             #70% antrenare
val_size = int(0.15 * len(full_dataset_train))              #15% validare
test_size = len(full_dataset_train) - train_size - val_size #15% testare
train_dataset, val_dataset, test_dataset = random_split( #impartire aleatoare a datasetului
    full_dataset_train, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(1)
)

indices ={
    'train_indices': train_dataset.indices,
    'val_indices': val_dataset.indices,
    'test_indices': test_dataset.indices
}

with open('/content/indices.json', 'w') as f:
    json.dump(indices, f)

with open('/content/drive/MyDrive/comparare5/indices.json', 'w') as f:
    json.dump(indices, f)


#aplicare transformari
train_dataset = Subset(full_dataset_train, indices['train_indices'])
val_dataset = Subset(full_dataset_val_test, indices['val_indices'])
test_dataset = Subset(full_dataset_val_test, indices['test_indices'])

#dataloader transforma datele in batches de cate 64 img
train_loader = DataLoader(train_dataset,batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset,batch_size=64)
test_loader = DataLoader(test_dataset,batch_size=64)

#retea cnn
class SolarPanelCNN(nn.Module):
    def __init__(self):
        super().__init__() #apelare constructor pt initializare

        #strat 1: 224x224 - 112x112 (după pool)
        self.conv1 = nn.Conv2d(3, 32, kernel_size= 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        #strat 2: 112x112 - 56x56
        self.conv2 = nn.Conv2d(32, 64, kernel_size= 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        #strat 3: 56x56 - 28x28
        self.conv3 = nn.Conv2d(64, 128, kernel_size= 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        #strat 4: 28x28 - 14x14
        self.conv4 = nn.Conv2d(128, 256, kernel_size= 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2,2) # reducere dimensiuni imagini la jumatate

        #straturi liniare
        #imaginea de 224 a fost redusă de 4 ori prin pooling (2^4 = 16)
        # 224 / 16 = 14, deci avem 256 filtre de dimensiune 14x14
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 6)

        self.dropout = nn.Dropout(0.4)#previne overfitting ignora 40% neuroni la fiecare pas

    def forward(self, x):
      #trecere date prin retea
        #convolutie, normalizare, relu, pooling
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool(torch.relu(self.bn4(self.conv4(x))))

        #transforma imaginea in vector unidimensional
        x = torch.flatten(x,1)

        #clasificare prin straturi
        x = torch.relu(self.fc1(x)) #trecere primul strat liniar
        x = self.dropout(x)         #aplicare dropout

        x = torch.relu(self.fc2(x)) #trecere pal doilea strat liniar
        x = self.dropout(x)         #aplicare dropout

        x = self.fc3(x)             #trecere pe al treilea strat liniar

        return x

model = SolarPanelCNN().to(device) #instantiere si trimitere pe gpu

#fct de pierdere crossentropy, tine cont de greutati si previne overfitting
loss_function = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

#optimizare folosing weights si biases si learing rate cu valoarea standard
optimizer = optim.Adam(model.parameters(), lr=0.0005)



#antrenare
epochs = 50               #epoci de antrenare
best_val = float('inf')   #cea mai mica valoare a pierderii, initializare cu infinit pt ca prima valoare calculata sa poata fi salvata
early_stop = 5            #se opreste daca modelul nu se imbunatateste 5 epoci la rand
counter = 0               #contor nr epoci fara imbunatatire
train_losses = []
val_losses = []
train_acc_list =[]
val_acc_list = []

#pornire cronometru
start_time = time.time()

#antenare retea
for epoch in range(epochs):
    model.train()  #mod antrenare
    train_loss = 0 #eroarea finala
    train_correct = 0
    train_total = 0

    #imparire date in batch-uri, bucla trece prin pachete pana termina setul de date
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()            #resetare gadienti
        outputs = model(imgs)            #predictie
        loss = loss_function(outputs, labels)#calcul eroare
        loss.backward()                  #backpropagation calcul gradienti

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()                 #actualizare ponderi

        train_loss += loss.item() * imgs.size(0)       #eroare finala

        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    #validare
    model.eval() #mod evaluare
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad(): #nu se mai calculeaza gradientii
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)             #predictie
            loss = loss_function(outputs, labels) #calcul eroare

            val_loss += loss.item() * imgs.size(0)          #eroare finala

            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    #calcul medii pe epoca
    epoch_train_loss = train_loss / len(train_loader.dataset)
    epoch_val_loss = val_loss / len(val_loader.dataset)
    epoch_train_acc = 100 * train_correct / train_total
    epoch_val_acc = 100 * val_correct / val_total

    #salvare in liste pentru grafice
    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)
    train_acc_list.append(epoch_train_acc)
    val_acc_list.append(epoch_val_acc)

    print(f"Epoca {epoch+1} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}| Val Acc: {epoch_val_acc:.2f}%")


    #salveaza cel mai bun model
    if epoch_val_loss < best_val:
        best_val = epoch_val_loss
        counter = 0
        torch.save(model.state_dict(), "/content/drive/MyDrive/comparare5/simple4straturi.pth")
    else:
        counter += 1 #contor pt oprire
        if counter >= early_stop:
            print("Early stopping")
            break


end_time = time.time() #oprire cronometru
duration = end_time - start_time
print(f"Antrenament finalizat în: {duration/60:.2f} minute")

#testare
#incarcare model
model.load_state_dict(torch.load("/content/drive/MyDrive/comparare5/simple4straturi.pth"))
model.eval() #mod evaluare

#liste pentru predictii si etichete
all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        _, preds = torch.max(model(imgs), 1)    #alege clasa cu probabilitate maxima
        all_preds.extend(preds.cpu().numpy())   #mutare date inapoi de pe gpu pe cpu
        all_labels.extend(labels.cpu().numpy())

#matrice confuzie
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=full_dataset_train.classes,
            yticklabels=full_dataset_train.classes)

plt.savefig("/content/drive/MyDrive/comparare5/matrice_confuzie_4straturi.png", dpi=300, bbox_inches='tight')

plt.show()

plt.figure(figsize=(15, 5))

#grafic loss
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(val_losses, label='Val Loss', color='red')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Evoluție Pierdere (Loss)')
plt.legend()
plt.grid(True)

#grafic acuratete
plt.subplot(1, 2, 2)
plt.plot(train_acc_list, label='Train Accuracy', color='blue')
plt.plot(val_acc_list, label='Val Accuracy', color='red')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Evoluție Acuratețe')
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("/content/drive/MyDrive/comparare5/grafice_evolutie_4straturi.png", dpi=300, bbox_inches='tight')

plt.show()


# calcul acuratete finala
accuracy = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
print(f"\nACURATEȚE: {accuracy:.2f}%")
