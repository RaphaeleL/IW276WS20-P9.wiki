# IW276WS20-P9

Personen Detection mit YoloV3 und YoloV3-Tiny im Rahmen eines Hochschul Projektes.

## Zusammenfassung / Abstract

Der Begriff "Smart Cities" steht für die Entwicklung und Nutzung digitaler Technologien um Städte in verschiedenen Aspekten fortschrittlicher zu machen. Dazu gehören Wirtschaft, Nachhaltigkeit, Energie und Umwelt, Mobilität und Gesundheit.

In diesem Zusammenhang entwicklen wir eine intelligente Videoauswerteinheit die es ermöglichen soll weiträumig Personen zu erfassen, um so verschiedene Mehrwertdienste anbieten zu können.
Dabei liegt der Fokus auf eine größere Anzahl an Personen an öffentlichen Plätzen.

### Keywords 

YoloV3 | YoloV3 - Tiny | Python3 | pip3 | Jetson Nano | Google Colab | PyTorch | Darknet | AI

## Einführung

Mit der Einführung von neuronalen Netzen und künstlicher Intelligenz wurde in vielerlei Hinsicht, der Anwendungszweck Detection, Mustererkennung und Verarbeitung im Bildbereich auf eine Abstraktionsebene gehoben, die es jedem ermöglichen soll, für seine Anwendungszwecke dieses zu gebrauchen. Die Motivation liegt in der Herausforderung diese neuronale Netz so zu trainieren, dass es möglichst alle zu erkennende Objekte findet und dies möglichst schnell.

## Aufgabenanalyse

In diesem Projekt soll ein neuronales Netz trainiert werden, um dieses dann virtualisiert in einer Docker Instanz laufen zu lassen, die auf einem Nvidia Jetson Nano gehostet ist. Das neuronale Netz soll derart trainiert werden, dass es möglichst alle Menschen auf einem Foto/Video erkennen soll. In der Praxis soll es dann möglich sein, dass so viele Personen wie möglich aus einer Menschenmenge herausgefiltert werden. Dabei ist die Schwierigkeit aus der Kombination zwischen einem möglichst schnellen Ergebnis und der exakten Aussage. Diese Kombination aus zwei komplexen Faktoren, erschweren die Entwicklung der KI.

## Lösungsansatz

Hierbei soll eine reine Terminal - Anwendung geschrieben werden, welche auf Basis von YoloV3 und PyTorch (Darknet steht auch zur Auswahl, Entscheidung für PyTorch) läuft. Der Code bzw. die K.I. soll jegliche Personen erkennen und mit sogenannten BBoxen versehen. Da es sich um eine Challenge mit zwei anderen Gruppen handelt ist Schnellig- und Genauigkeit die oberste Priorität, daher wird auf ein bereits vortrainiertes Netz von Github (Ultralytics) zurückgegriffen. Mit dem vortrainierten Netz besitzt man eine stabile Basis auf der man durch ein ,für unseren Anwendungsfall angepasstes, Training aufbauen kann.

Je größer der Datensatz, desto besser ist das Training eines neuronalen Netzes. Jedoch besteht der für das Projekt bereitgestellte Datensatz nur aus 390 Bildern zum Trainieren und 134 Bildern zum Testen. Um den Datensatz zu erhöhen haben wir uns entschieden die Bilder zu augmentieren. Unter Augmentierung bei neuronalen Netzen versteht man das Verändern der Bilder, sodass mehr Daten zu Verfügung stehen. Beispiele für Augmentierungen sind.

* Drehen
* Spiegeln
* Veränderung der Farbkanäle
* Bildrauschen

Letzendlich haben wir uns entschieden den Datensatz zu verdoppeln indem wir ein Blur-Effekt über die Bilder legen. Andere Augmentierung wie beispielsweise das Drehen hätten ein Neuberechnen der Bounding Boxes verlangt. Außerderm hat man bei ersten Tests gesehen, dass besonders kleine und leicht verpixelte Personen im Hintergund meist nicht detektiert wurden. Aus diesem Gedanken entstand die Theorie, dass man mit geblurten Bildern im Training die Präzision in solchen Fällen erhöhen kann.

Eine weitere Trainingmethode die wir einsetzen ist das multisized Training. Dabei wird die Größe der Bilder zufällig innerhalb eines zuvor gesetzten Bereichs verändert. Da Personen auf einer großen Fläche detektiert werden sollen variiert die Größe der Personen stark abhängig vom Abstand zur Kamera. Deswegen erwarten wir bessere Ergebnisse durch das Einsetzen von multisized Training.

### Programmiersprache

* _Python3_: als Standard für Maschinelles Lernen.

**Personenerkennung**

* _PyTorch_: eine von Facebook erstellte Programmbibliothek, ausgelegt auf Maschinelles Lernen für Python(3).
* _Panda - Datensatz_: ein Datensatz voller verschiedenster Bilder von Menschenansammlungen mit denen das Netz trainiert wird.

**Bildverarbeitung**

* _Pillow_: Python Imaging Library, Bibliothek um Bilder u. a. zu öffnen. Leichtgewichtigt und ausführlich Dokumentiert.
* _opencv-python_: OpenCV ist ebenso gut dokumentiert doch kann Bilder auch bearbeiten (Vorteil im Training durch Training mit blur Fotos).

**Design**

1. Einlesen der zu detektierenden Bilder.
2. Einbindung der zu verwendenen Konfigurations Informationen
> 1. Vortrainiertes PyTorch Netz (yolov3.pt / yolov3-tiny.pt)
> 2. Konfigurations Datei für das Netz selbst (yolov3.cfg / yolov3-tiny.cfg)
> 3. Klassen Namen Übersichts Datei (Enthällt nur persons und kann somit durch eine Variable ersetzt werden, names.data)
> 4. Setzten des Output Folders (Speicherort der Detektierten Bilder mit BBoxen)
> 5. Genauigkeitsgrenze setzten (ab wann soll eine erkannte Person verworfen werden?)
3. Herunterskalieren der Bilder, um ein einheitliches Format der Bilder zu haben welche Verarbeitet werden.
4. Erkennung der Personen mittels einem Model.
5. Auf einer Kopie des Fotos, die Genauigkeit und die FPS schreiben, sowie für jede Person eine Bounding Box zeichnen.

## Implementierung

### Vorbereiten des Datensatzes für das Training

Um das Training so effektiv wie nur möglich zu gestalten, mussten die Bilder verfielfälltig werden. Dabei wurde auf die bereits verwendete OpenCV Bibliothek zurückgegriffen. Jeder Trainingsdatensatz wurde in verschiedenste Effekte umgewandelt und kopiert (zum Beispiel der Blur oder Negativ Effekt). Somit kann das Netz auch mit verschwommenen Bilder auch auch Bilder welche eine schlechte Witterung haben, zurecht kommen. Somit wurde der Trainingsdatensatz schnell verfielfälltigt.

### Training

Für das Training wird zuerst Konfigurations Informationen und Gewichte eingelesen ein um das zu trainierende neuronale Netz zu laden. Das Training selbst ist in Epochen eingeteilt. Jede Epoche werden alle Traingsbilder und die darin enthaltenen Bounding Boxes der Personen dem Netz übergeben. Mit den darin enthaltenen Informationen lernt das Netz Schritt für Schritt welche Informationen es beim Detektieren beachten muss.

Nach jeder Epoche wird das resultierende Netz mit Testdaten evaluiert. Dabei versucht das Netz zunächst selbst die Bounding Boxes zu berechnen und vergleicht diese dann mit den "wahren" Bounding Boxes. Mehr Informationen zur Evalutaion sind im nächsten Paragraph.

Da so ein Training mehrere Tage laufen kann werden die Gewichtungen des Netzes jede Epoche abgespeichert. Sollte also ein Training unterbrochen werden, kann es an der selben Stelle fortgesetzt werden. Außerdem werden nach Ende einer Evaluation dessen Ergebnise separat gespeichert um sie im Nachhinein analysieren zu können. Ist das Ergebnis der Evaluation das bisher beste Ergebnis so wird die Gewichtung des Netzes ebenfalls separat abgespeichert.

### Evaluation

Um ein Netz zu evaluieren werden die vom Netz detektierten Bounding Boxes mit dem sogenannten Ground Truth also den eigentlichen Bounding Boxes verglichen. Zunächst wird die 'Intersection over Union' oder kurz IoU berechnet in dem man die überlappende Fläche mit der Gesamtfläche beider Bounding Boxes dividiert.

Ab einer bestimmten Schwelle wird die detektierte Bounding Box als True Positive (TP) oder als False Positive(FP) gesehen. Abhängig von der benötigten Präzision nimmt man eine höhere Schwelle, jedoch wird generell 0.5 genommen, wofür auch wir uns dann entschieden haben.

Jedoch gibt es eine weitere Bedingung für eine Bounding Box um als TP gesehen zu werden. Wenn das Netz eine Objekt detektiert gibt es außerdem aus mit welcher Wahrscheinlichkeit das Netz damit rechnet, dass das gefundene Objekt tatsächlich dieses Objekt ist. Dieser Wert wird Confidence Score genannt. Ist dieser unter einer gesetzten Schwellle wird die Bounding Box ebenfalls als FP gesehen selbst wenn sein IoU über 0.5 ist.

Sollte im Ground Truth eine Bounding Box existieren die gar nicht erst vom Netz detektiert wurde wird es als False Negative (FN) gezählt. Zuletzt werden die Werte berechnet die dazu verwendet werden die Performance des Netzes zu evaluieren. Nämlich Trefferquote und Genauigkeit.

Abhängig von der berechneten Genauigkeit und Trefferquote wird dann entschieden ob die Gewichtung des Netzes nochmals separat als best.pt gespeichert werden, oder nicht.

### Docker

Als 'neue' Vorgabe, galt einen Docker Container zu verwenden. Hierbei ist zu erwähnen das wir uns gegen einen gemounteten Ordner zwischen Docker und Host entschieden haben. Wir entschieden uns für einen vielleicht umständlichen, aber für uns eleganteren und einfacheren Weg. Die Detection schreibt alle gefunden Bounding Boxen mit dessen Foto einen Output Folder. Diesen Kopieren wir mit Befehl 1 auf die Jetson Nano. Greift man mit der Jetson Nano per SSH zu kann man diesen nun mit Befehl 2 auf den eigenen Lokalen Computer kopieren oder man entscheidet sich gegen SSH und für SSH -X.

* _Befehl 1_: `sudo docker cp <container_id>:<output_folder_docker> <target_folder_host>`
* _Befehl 2_: `scp -r <username_jetson_nano>@<ip_jetson_nano:<target_folder_host> <local_machine_target_folder>`

### Detection

Der komplette Datensatz, der nach Personen detektiert werden soll, wird in einen Dataloader geschrieben um eine einheitliche Schnittstelle für die Iteration und Ausgabe mithilfe der tqdm Bibliothek von Python zu bieten. Nun wird duch jedes Bild iteriert und auf Personen überprüft. Dabei wird die Zeit gemessen und in eine Liste geschrieben. Um die Resultate analysieren zu können werden durch die detektierten Bounding Boxes iteriert und ihre Kooridnaten im COCO-Format (x_topLeft, y_topLeft, width, height) und ihrem confidence score in einer JSON Datei gespeichert. Da die Koordinaten und Längen zu diesem Zeitpunkt normiert sind werden sie noch mit der Breite bzw. Höhe des Bildes multipliziert. Um visuelle Ergebnisse zu haben werden die gefundenen Bounding Boxes ebenfalls mithilfe von OpenCV auf die Bilder gezeichnet und im output Ordner gespeichert.

## Contributers 
* ElFerdinando
* zannex 
* RaphaeleL (ich)

