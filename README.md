# MNIST: Handgeschriebene Ziffern mit einem CNN erkennen

Dieses Projekt untersucht, wie Architektur, Lernrate, Lernraten-Absenkung, Momentum und Dropout die Erkennung der Ziffern 0–9 beeinflussen. Das fertig ausgeführte Notebook enthält Code-Kommentare, Ergebnisse und Interpretationen pro Aufgabe.

**Finales Ergebnis:** 9.921 von 10.000 Testbildern richtig erkannt, entsprechend **99,21 % Testgenauigkeit**. Das gespeicherte Modell wurde erneut geladen und auf dem vollständigen Testdatensatz überprüft.

## Dateien

| Datei / Ordner | Inhalt |
|---|---|
| `completed/mnist-completed.ipynb` | Fertiges Notebook mit gespeicherten Ausgaben und Grafiken |
| `completed/results_task4.json` | Alle 48 Ergebnisse des Architekturvergleichs |
| `completed/experiments/` | 23 weitere Versuche, inklusive Konfiguration und Lernkurven als JSON |
| `completed/best_model.keras` | Gespeichertes finales Modell |
| `completed/final_model_info.json` | Name und Ergebnis des finalen Modells |
| `completed/verification.json` | Ergebnis der separaten Prüfung nach erneutem Laden |
| `figures/` | Trainingsdiagramme, Konfusionsmatrix, Bericht und Visualisierungen |
| `data/mnist.npz` | MNIST-Bilder und Labels zum lokalen Laden ohne Download |
| `requirements.txt` | Direkt verwendete Python-Pakete mit Versionsnummern |

## Notebook öffnen und Umgebung einrichten

Zum Lesen reichen die gespeicherten Notebook-Ausgaben; dafür muss kein Training gestartet werden. Alle 77 gespeicherten Abbildungen sind direkt im Notebook eingebettet.

Das gesamte Repository über **Code → Download ZIP** herunterladen und vollständig entpacken. In VS Code den entpackten Hauptordner öffnen. Die Unterordner `completed/`, `data/` und `figures/` zusammen behalten. Für das Ausführen genügt die Notebook-Datei allein nicht, da sie gespeicherte Versuchsergebnisse und weitere Dateien verwendet.

Für die Ausführung wurde Python **3.13.5 auf einem Mac mit Apple Silicon** verwendet. TensorFlow lief auf der CPU. Die angegebenen Paketversionen dokumentieren diese Umgebung; andere Betriebssysteme oder Hardware wurden nicht geprüft.

Im Projektordner eine eigene Umgebung erstellen:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Unter Windows heißen die entsprechenden Aufrufe beispielsweise `py -3.13 -m venv .venv` und `.venv\Scripts\python -m pip install -r requirements.txt`.

Alternativ kann die Browser-Oberfläche von Jupyter Notebook mit dem Paket `notebook==7.6.3` aus `requirements.txt` gestartet werden:

```bash
.venv/bin/python -m notebook
```

Unter Windows: `.venv\Scripts\python -m notebook`. In der geöffneten Oberfläche `completed/mnist-completed.ipynb` auswählen. Zum Lesen der gespeicherten Ausgaben keine Zellen starten. Die Versionsliste enthält die Trainingspakete der ursprünglichen Umgebung und zusätzlich das Notebook-Paket; eine Neuinstallation auf jedem Betriebssystem wurde nicht geprüft.

In VS Code die Erweiterungen **Python** und **Jupyter** verwenden, `completed/mnist-completed.ipynb` öffnen und oben rechts die lokale `.venv` als Kernel auswählen. Zellen mit **Shift + Enter** der Reihe nach ausführen.

**Wichtig zum erneuten Ausführen:**

- Änderungen an Kommentaren oder Markdown benötigen keinen neuen Trainingslauf.
- Nach einem Kernel-Neustart fehlen Variablen im Speicher. Die Imports, Funktionsdefinitionen und Datenvorbereitung müssen dann erneut ausgeführt werden.
- Task 2 teilt Pixelwerte durch 255. Diese Zelle nur einmal nach dem Laden der Rohdaten ausführen; bei einer Wiederholung zuerst die Daten neu laden und Task 0 wiederholen.
- Task 4 lädt standardmäßig die 48 gespeicherten Ergebnisse. Nur mit `RETRAIN_ARCHITECTURES = True` wird das gesamte Raster neu trainiert.
- Tasks 6, 8, 10 und 12 verwenden gespeicherte Versuche erneut, wenn ihre Konfiguration mit dem Cache übereinstimmt. Für bewusst neue Zufallswiederholungen neue Versuchsnamen verwenden oder die betreffenden JSON-Dateien vorher sichern und entfernen.
- Task 14 trainiert das finale Modell bei erneuter Ausführung nochmals. Zum bloßen Anschauen der Ergebnisse ist das nicht erforderlich.
- Das ursprüngliche vollständige Architekturtraining mit 15 Epochen dauerte auf dem verwendeten Mac etwa **125 Minuten**. Das ist keine Laufzeitgarantie für andere Rechner.

## Daten und Versuchsaufbau

MNIST enthält 60.000 Trainingsbilder und 10.000 Testbilder mit jeweils 28 × 28 Graustufenpixeln. Die ganzzahligen Labels geben die tatsächliche Ziffer an. Der Datensatz ist unter `data/mnist.npz` im Repository enthalten. Das korrigierte Notebook lädt zuerst diese Datei und benötigt dafür keinen Download. Falls sie fehlt, prüft es den Keras-Cache des jeweiligen Benutzers unter `~/.keras/datasets/mnist.npz`; erst wenn auch dort keine Datei liegt, versucht Keras den Download. Die Bilder sind in Arrays gespeichert, nicht als 70.000 einzelne Bilddateien. Die Python-Umgebung `.venv` wird auf jedem Gerät separat eingerichtet und nicht ins Repository aufgenommen. Für die erstmalige Installation der Python-Pakete wird normalerweise Internet benötigt.

`validation_split=0.1` reserviert 6.000 der 60.000 Trainingsbilder für die Validierung. Die Gewichte lernen aus den übrigen 54.000 Bildern. Die 10.000 Testbilder werden nicht für Gewichts-Updates verwendet.

Ab Task 6 wird eine feste, kleinere Architektur verwendet: **3 CNN-Blöcke, 10/20/40 Filter, 50 Dense-Neuronen**. Diese erreichte im Architekturvergleich 98,03 % Testgenauigkeit gegenüber 98,54 % beim größten Gewinner. Das spart Rechenzeit bei nur 0,51 Prozentpunkten Abstand im ursprünglichen Vergleich.

Die weiteren Versuche verwenden jeweils **15 Epochen**, Batchgröße **128**, SGD und einen festen Start-Seed **42**. Einstellungen werden anhand der **Validierungsgenauigkeit der letzten Epoche** ausgewählt. Das finale Modell wird mit Seed **123** neu trainiert. Es wird kein Early Stopping verwendet und kein Zwischenstand mit der besten Epoche wiederhergestellt.

## Aufgaben: Was wurde gemacht und warum?

### Task 0 – Eingabeform vorbereiten

`X_train` und `X_test` werden auf `(N, 28, 28, 1)` umgeformt. Die zusätzliche letzte Dimension steht für den einen Graustufenkanal, den `Conv2D` im Channels-last-Format erwartet. `-1` lässt NumPy die Bildanzahl bestimmen. Die Pixelinhalte ändern sich dabei nicht.

### Task 1 – Dimensionen kontrollieren

Die Formen der Bilder und der ursprünglichen Labels werden ausgegeben. Erwartet werden `(60000, 28, 28, 1)`, `(10000, 28, 28, 1)`, `(60000,)` und `(10000,)`. Diese Kontrolle stellt sicher, dass zu jedem Bild genau ein Label gehört.

### Task 2 – Pixelwerte normalisieren

Die Bilder werden in `float32` umgewandelt und durch `255.0` geteilt. Dadurch liegen die Intensitäten zwischen 0 und 1. Eine einheitliche Skala erleichtert die numerische Optimierung. Minimum und Maximum werden zur Kontrolle ausgegeben.

### Task 3 – One-hot-Encoding

`to_categorical` wandelt die Labels in Vektoren mit zehn Einträgen um. Nur die Position der richtigen Ziffer ist 1. Die neuen Variablen heißen `Y_train` und `Y_test`; die ursprünglichen `y_train` und `y_test` bleiben für spätere Auswertungen erhalten. Die Darstellung passt zur Softmax-Ausgabe mit zehn Klassen und zum verwendeten Loss `categorical_crossentropy`.

### Task 4 – Architektur vergleichen

Getestet werden 1/2/3/4 CNN-Blöcke, 5/10/20/40 initiale Filter und 50/100/200 Dense-Neuronen: **48 Kombinationen mit je 15 Epochen**. Pro weiterem Block verdoppelt sich die Filterzahl. Lernrate 0,01, SGD, kein Momentum und kein Dropout bleiben konstant. Jede Konfiguration wird mit ihrer Testgenauigkeit gespeichert.

Convolution und Pooling verwenden `padding="same"`. Dies ist eine dokumentierte Korrektur gegenüber der Vorlage: Ohne geeignetes Padding würden die räumlichen Dimensionen bei vier Blöcken zu klein. Die Einstellung gilt für alle verglichenen Modelle.

### Task 5 – Architektur-Ergebnisse interpretieren

Die Testgenauigkeiten werden nach Tiefe zusammengefasst. Das beste einzelne Modell hat **4 Blöcke, 40 initiale Filter und 200 Dense-Neuronen** und erreicht **98,54 %**. Mehr Filter oder Dense-Neuronen verbessern die Genauigkeit nicht in jedem einzelnen Vergleich. Für die folgenden Versuche wird aus Laufzeitgründen die oben beschriebene kompakte Architektur festgehalten.

### Task 6 – Konstante Lernraten vergleichen

Zunächst werden `0.1`, `0.01`, `0.001` und `0.0001` getestet. Danach folgen die halbe und doppelte Lernrate des besten groben Versuchs: hier `0.05` und `0.2`. So wird erst eine Größenordnung gesucht und dann gezielt verfeinert. Insgesamt sind es **6 Versuche**.

### Task 7 – Lernraten-Ergebnisse interpretieren

Die nach Validierung ausgewählte konstante Lernrate ist **0,2**: **98,65 % Validierungs- und 98,39 % Testgenauigkeit**. Die Lernrate 0,0001 erreicht nach 15 Epochen lediglich 25,25 % Validierungsgenauigkeit. Das beschreibt langsame Konvergenz im festen Zeitbudget, nicht eine grundsätzliche Unbrauchbarkeit kleiner Lernraten. Beim Gewinner steigt der Validierungsverlust gegenüber seinem Minimum zum Schluss wieder an, was auf etwas spätes Overfitting hindeutet.

### Task 8 – Exponentielle Lernraten-Absenkung

Die gleiche Suche wird mit `ExponentialDecay` wiederholt: vier grobe und zwei verfeinerte Startwerte, insgesamt **6 Versuche**. Über die geplanten Trainingsschritte sinkt die Lernrate auf ungefähr ein Zehntel des Anfangswerts. Die Zahl der Absenkungsschritte berücksichtigt die tatsächlich zum Lernen verwendeten 54.000 Bilder und die jeweilige Epochenzahl. Das vermeidet einen unpassenden Zeitplan aus globalen oder falschen Schrittzahlen.

### Task 9 – Absenkung mit konstanter Lernrate vergleichen

Die beste Startlernrate mit Absenkung ist **0,2**, mit **98,95 % Validierungs- und 98,95 % Testgenauigkeit**. Im Vergleich zum nach Validierung ausgewählten konstanten Versuch steigt die Validierungsgenauigkeit um etwa 0,30 Prozentpunkte. Ein fallender Zeitplan erlaubt größere Schritte am Anfang und kleinere Updates zum Ende. Die gemessenen Unterschiede sind Einzelversuche und keine statistische Absicherung.

### Task 10 – Momentum vergleichen

Bei festgehaltener Lernrate und Absenkung werden **0,6 / 0,7 / 0,8 / 0,9** getestet, insgesamt **4 neue Versuche**. Momentum übernimmt einen Anteil der bisherigen Update-Richtung und verändert dadurch die Optimierung. Der bestehende Versuch ohne Momentum bleibt als Baseline auswählbar.

### Task 11 – Momentum-Ergebnisse interpretieren

Momentum **0,6** erreicht **99,12 % Validierungs- und 99,02 % Testgenauigkeit**. Größere getestete Momentum-Werte bringen hier keine weitere Verbesserung; 0,9 erreicht 97,30 % Validierungsgenauigkeit. Momentum muss zur Lernrate passen und ist kein Parameter, bei dem ein größerer Wert automatisch besser ist.

### Task 12 – Dropout vergleichen

Es werden **7 Versuche** ausgeführt: `(CNN, Dense)` = `(0,0)`, `(0.2,0)`, `(0.3,0)`, `(0.5,0)`, `(0,0.2)`, `(0,0.3)`, `(0,0.5)`. Im CNN wird `SpatialDropout2D`, im Dense-Teil gewöhnliches `Dropout` verwendet. Alle übrigen Einstellungen bleiben konstant.

Dieser Ansatz verändert jeweils nur eine Dropout-Stelle und benötigt weniger Versuche als das vollständige 16er-Raster. Er misst die individuellen Effekte; Kombinationseffekte zweier gleichzeitig positiver Dropout-Raten werden nicht untersucht.

### Task 13 – Dropout-Ergebnisse interpretieren

Nach Validierung gewinnt **kein CNN-Dropout und Dense-Dropout 0,5** mit **99,25 % Validierungs- und 99,13 % Testgenauigkeit**. Die Baseline ohne Dropout erreicht 99,12 % Validierungsgenauigkeit. CNN-Dropout 0,2 hat in diesem Vergleich zwar 99,21 % Testgenauigkeit, wird aber nicht anhand dieses Testwerts ausgewählt. So bleibt die Auswahlregel konsistent. Die Unterschiede sind klein und können teilweise durch Zufall entstehen.

### Task 14 – Finales Modell trainieren

Die ausgewählte kompakte Architektur wird mit Startlernrate **0,2**, exponentieller Absenkung, Momentum **0,6**, CNN-Dropout **0,0** und Dense-Dropout **0,5** für **15 Epochen** neu trainiert. Ein neuer Seed 123 liefert eine neue Initialisierung. Ergebnis: **99,21 % Testgenauigkeit**. Wegen der unterschiedlichen Initialisierung muss der Wert nicht identisch mit dem entsprechenden Suchversuch sein.

### Task 15 – Vorhersagen erstellen

`predict` erzeugt für jedes Testbild zehn Klassenwahrscheinlichkeiten: Form `(10000, 10)`. `argmax(axis=1)` wählt die wahrscheinlichste Ziffer. Die Referenz bleibt das ursprüngliche ganzzahlige `y_test`.

### Task 16 – Konfusionsmatrix und Bericht

Die Konfusionsmatrix zeigt tatsächliche Ziffern in den Zeilen und vorhergesagte Ziffern in den Spalten. Der Classification Report ergänzt Precision, Recall, F1 und Support pro Klasse. Dadurch werden Schwächen sichtbar, die in einer einzigen Gesamtgenauigkeit untergehen können. Die Ausgaben werden angezeigt und separat gespeichert.

### Task 17 – Fehler interpretieren

**79 von 10.000 Bildern** werden falsch klassifiziert. Die größte einzelne Verwechslung ist die tatsächliche **5 als 3**, mit **6 Fällen**. Die Ziffer 6 hat den niedrigsten Recall (98,85 %), die Ziffer 8 den niedrigsten F1-Wert (98,97 %) und die Ziffer 1 den höchsten F1-Wert (99,52 %). Macro- und gewichteter F1 liegen beide bei ungefähr 99,21 %; die Leistung ist über die Klassen hinweg relativ gleichmäßig.

### Task 18 – Modell speichern und Laden prüfen

Das Modell wird als `completed/best_model.keras` gespeichert. Das native Keras-Format enthält Architektur, Gewichte und Optimizer-Zustand. Eine separate Prüfung lädt die Datei neu, erzeugt erneut Vorhersagen für alle 10.000 Testbilder, kontrolliert deren Form und Wahrscheinlichkeitssummen und bestätigt **99,21 %** Genauigkeit.

Zusätzlich zeigt das Notebook die Filter der ersten Convolution-Schicht und ausgewählte Aktivierungen für zwei Testbilder. Pro Schicht werden höchstens acht Aktivierungskarten dargestellt, damit die Abbildungen lesbar bleiben.

## Aussagekraft und Grenzen

- Task 4 berichtet und vergleicht Testgenauigkeit entsprechend der Aufgabenstellung. Dadurch beeinflusst der Testdatensatz bereits die Architektur-Exploration. Die finale Testgenauigkeit ist deshalb **keine vollständig unabhängige, unberührte Benchmark-Schätzung**.
- Ab Task 6 werden Einstellungen nach Validierung gewählt; die Testwerte werden separat berichtet.
- Jede Konfiguration wurde nur einmal trainiert. Es gibt keine Konfidenzintervalle oder Mehrfachläufe pro Einstellung.
- Die weiteren Optimierungen gelten für die kompakte Architektur; sie beweisen nicht, dass die gleichen Einstellungen für jede andere Architektur optimal sind.
- Ergebnisse können auf anderer Hardware oder mit anderen Softwareversionen trotz gesetzter Seeds abweichen.
- Das Notebook wurde über Python ausgeführt; die gespeicherte Modelldatei und zentrale Ausgaben wurden überprüft. Die Einrichtung auf den Geräten der Teammitglieder muss separat erfolgen.

## Referenzen

- [Keras MNIST-Datensatz](https://keras.io/api/datasets/mnist/)
- [Keras Model Training](https://keras.io/api/models/model_training_apis/)
- [TensorFlow ExponentialDecay](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/schedules/ExponentialDecay)
- [scikit-learn Classification Report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
