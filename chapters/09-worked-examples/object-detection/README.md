# Detect objects at 150 frames per second

An example from [Chapter 09](../).

A fast camera watches something that doesn't wait, such as parts on a belt or a ball in flight. It sends 150 Full HD frames a second. Each one needs boxes around the objects in it, and no frame should be skipped.

That's a deadline, not a speed target. A new frame arrives every 6.67 ms. If the work takes longer than that on average, frames pile up and some have to be thrown away. If it's fast enough on average but sometimes stalls, the results come late.

The Python scripts are in the [`python`](python/) folder. Run the commands on this page from there, unless the text says otherwise. [The same detector in Swift](#the-same-detector-in-swift) is in [`swift`](swift/).

All numbers come from the M5 MacBook Pro described in [Chapter 00](../../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.3, unless the text says otherwise).

## The model

The detector is [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), in two sizes. Its code and weights are under the Apache 2.0 licence. Check the licence before you pick a detector: some popular ones use the AGPL, which can put conditions on the product you build around them. [Two newer detectors](#two-newer-detectors) take the same test further down, and one of them uses the AGPL.

| Model | Parameters | Input it's scored at | COCO accuracy (mAP) |
|---|---:|---|---:|
| YOLOX-Tiny | 5.06M | 416 × 416 | 32.8 |
| YOLOX-S | 9.0M | 640 × 640 | 40.5 |

The accuracy figures are the authors' own. COCO (Common Objects in Context) is a public set of labelled photos that most detectors are trained and scored on. Both models know its 80 everyday classes, such as person, car, dog and sports ball.

## Don't send the model padding

YOLOX is scored on a square input. A Full HD frame is 16:9, so fitting it into a square leaves grey bars over 44% of the input. The model spends as much work on a grey bar as on the picture.

YOLOX is built from convolutions, so it takes any size whose sides are multiples of 32. A 640 × 384 input shows the same picture at the same scale as 640 × 640, with 40% less area. For Tiny, 416 × 256 replaces 416 × 416.

## Keep every step on the Neural Engine

Ask Core ML for the Neural Engine, and it still puts what the Neural Engine won't take somewhere else. The converter prints that plan. For YOLOX it's 201 operations on the Neural Engine and 2 on the CPU.

Those two are pooling steps. A pool replaces each value with the largest one in the square around it, and YOLOX has three side by side, 5 × 5, 9 × 9 and 13 × 13. The two large ones are the ones that moved. But two 5 × 5 pools in a row cover exactly 9 × 9, and three cover 13 × 13. Built that way, the model gives the same output to the last digit, and the whole plan stays on the Neural Engine.

`--small-pools` makes that change. It needs no training and no new weights, and it turned out to matter more than anything else in this example.

## Run it

[`detect_stream.py`](python/detect_stream.py) converts the model to Core ML and then plays a camera. Frames come due on a clock, whether or not the last one is finished. Up to three can wait. After that, the oldest is dropped.

It uses the Core ML environment from [Chapter 08](../../08-neural-engine/#what-you-need), with a few more packages. If you made that environment from `requirements/coreml.txt`, they're already there:

```
uv pip install --python ~/.venvs/coreml/bin/python torch==2.7.0 torchvision==0.22.0 opencv-python-headless pillow loguru tabulate psutil pycocotools
git clone https://github.com/Megvii-BaseDetection/YOLOX.git ~/detect/YOLOX
git -C ~/detect/YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
source ~/.venvs/coreml/bin/activate
```

Git may warn that two paths in YOLOX have collided. They're two Android demo files whose names differ only in capital letters, and nothing here uses them.

Convert a model once, then run it:

```
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --convert --small-pools --model yolox_s --size 640x384
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --small-pools --model yolox_s --size 640x384 --units CPU_AND_NE
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --small-pools --model yolox_s --size 640x384 --units CPU_AND_NE --fps 0 --seconds 10
```

The last command has no clock. It finds the top speed. Leave `--small-pools` out of all three to get the original model, and use `CPU_AND_GPU` for the GPU.

The frames are Full HD views that pan across one photo from the YOLOX repository. They're already in memory, as raw frames from a camera would be, so there's no video decoding in these times. Each step covers shrinking the frame, running the model and turning its output into boxes. Drawing the boxes isn't included. Neither is what a real camera adds: exposure, transfer, and frames that come a little early or late.

## Top speed

In frames per second, from one 10-second run each:

| Model and input | Neural Engine, original | Neural Engine, small pools | GPU, original | GPU, small pools |
|---|---:|---:|---:|---:|
| Tiny, 416 × 256 | 403 | 1,242 | 505 | 526 |
| Tiny, 416 × 416 | 212 | 569 | 401 | 430 |
| S, 640 × 384 | 148 | 549 | 297 | 323 |
| S, 640 × 640 | 79 | 272 | 201 | 224 |

Every figure includes the CPU work, which was about 0.3 ms a frame.

The small pools made the Neural Engine 2.7 to 3.7 times faster, and the GPU 4% to 11% faster. With the original model the GPU wins at every size. With small pools the Neural Engine does.

Removing the padding helped in every column. With small pools, it made the Neural Engine 2.2 times faster with Tiny and 2.0 times with S.

Neither change cost any detections in this test. Over 12 test frames, the PyTorch original found 36 objects with Tiny at both shapes, and 44 with S at both shapes. Core ML's 16-bit copies matched every one of them, with the same class and at least 90% overlap, on both units. One photo isn't an accuracy test, so check the wide shape on your own pictures.

## Holding 150 frames per second

Each setting ran twice for 30 seconds, or 4,500 frames, the second time in the opposite order. Where the two runs are shown, the first comes first. The delay runs from the moment a frame is due to the moment its boxes are ready. Power is CPU, GPU and Neural Engine together, from `powermetrics`, as in [Chapter 08](../../08-neural-engine/#recipe-4-measure-speed-and-power).

| Model and input | Unit | Dropped | 99% within | Worst | Power |
|---|---|---:|---:|---:|---:|
| Tiny, 416 × 256 | Neural Engine, small pools | 0, 0 | 5.1, 5.3 ms | 15.4 ms | 0.4, 0.5 W |
| | Neural Engine, original | 6, 0 | 8.3, 7.6 ms | 61.9 ms | 1.1, 1.0 W |
| | GPU, original | 389, 351 | 28.7, 28.8 ms | 38.9 ms | 1.5, 1.7 W |
| Tiny, 416 × 416 | Neural Engine, small pools | 0, 0 | 6.8, 7.0 ms | 11.1 ms | 0.5, 0.7 W |
| | Neural Engine, original | 6, 5 | 6.9, 6.9 ms | 30.9 ms | 2.6, 2.7 W |
| | GPU, original | 382, 384 | 29.7, 29.8 ms | 32.2 ms | 2.3, 2.3 W |
| S, 640 × 384 | Neural Engine, small pools | 0, 0 | 7.1, 7.1 ms | 18.9 ms | 1.0, 1.0 W |
| | Neural Engine, original | 52, 32 | 26.7, 26.6 ms | 30.8 ms | 8.2, 7.9 W |
| | GPU, original | 3, 16 | 21.4, 22.8 ms | 30.8 ms | 4.4, 4.5 W |
| S, 640 × 640 | Neural Engine, small pools | 1, 1 | 7.4, 7.4 ms | 29.7 ms | 2.0, 2.1 W |
| | Neural Engine, original | 2,147, 2,085 | 32.8, 32.4 ms | 46.8 ms | 7.3, 7.5 W |
| | GPU, original | 6, 6 | 7.4, 9.2 ms | 29.2 ms | 11.1, 10.7 W |

Two settings then ran for five minutes, 45,000 frames each, both on the Neural Engine with small pools:

| Model and input | Dropped | 99% within | Worst | Power |
|---|---:|---:|---:|---:|
| S, 640 × 384 | 0 | 7.0 ms | 19.3 ms | 0.8 W |
| S, 640 × 640 | 2 | 7.2 ms | 28.4 ms | 1.9 W |

## What the numbers show

- Two operations out of 203 decided the result. They cost S at 640 × 384 nearly three quarters of its speed, and about 7 W. The Neural Engine itself drew 1.9 W in the original runs. The CPU drew 6.0 to 6.3 W, and with small pools that fell to 0.3 W.
- A preference isn't a promise. Asking for the Neural Engine gave a model that ran, matched every object and was slow. Only the plan and the CPU's power showed why. Read the plan before you blame the hardware.
- A high top speed doesn't mean a steady camera. Tiny at 416 × 256 ran at 505 frames/s flat out on the GPU, more than three times what it needed, and still dropped about 8% of its frames. The GPU was drawing less than 1 W there, so it was probably running at a lower clock between frames. That wasn't checked.
- A top speed just above the target isn't safe either. The original S at 640 × 384 reached 148 frames/s on the Neural Engine, so every stall left it further behind.
- Heat wasn't a problem over five minutes. The delays stayed the same.
- A few stalls come from the rest of the system. The worst delay here was 62 ms. A buffer of three frames covers 20 ms, so a stall like that loses a few.

Two earlier sessions ran the original models on macOS 27.2.1. The top speeds were within 4% of these. The GPU held the rate better then: in the published session, the two Tiny settings dropped 0 and 4 frames of 4,500. What changed wasn't traced.

## Two newer detectors

YOLO26 and RF-DETR Nano took the same test, with the same frames. YOLO26 is mostly convolutions, like YOLOX. RF-DETR is a transformer, so it also shows how each unit handles a different design.

| Model | Parameters | COCO accuracy, from its makers | COCO accuracy, from Roboflow | Input here | Licence |
|---|---:|---:|---:|---|---|
| YOLOX-S | 9.0M | 40.5 | not listed | 640 × 384 | Apache 2.0 |
| YOLO26n | 2.4M | 40.9 | 40.3 | 640 × 384 | AGPL-3.0, or a paid licence |
| YOLO26s | 9.5M | 48.6 | 47.7 | 640 × 384 | AGPL-3.0, or a paid licence |
| RF-DETR Nano | 30.5M | 48.4 | 48.4 | 384 × 384 | Apache 2.0 |

Roboflow makes RF-DETR, so its table isn't neutral either. The YOLO scores are for a 640 × 640 input.

The inputs differ for a reason. RF-DETR is built to have the whole frame squashed into a square, so it has no padding to remove. It also gets 40% fewer pixels than the others here, so this isn't the same amount of work.

### Licences

No YOLO26 code or weights are in this book. You install Ultralytics' package yourself, export the model with it, and [`compare_detectors.py`](python/compare_detectors.py) only loads the files that come out. That keeps the book's code separate. It doesn't change the terms that apply to the model in your own product, so read those first. RF-DETR's Nano to Large detection models are Apache 2.0. Its smaller and larger ones have a different licence.

### Export and run

YOLO26 and RF-DETR each get their own environment:

```
uv venv --python 3.12 ~/detect/venv-ultralytics
uv pip install --python ~/detect/venv-ultralytics/bin/python ultralytics==8.4.244 coremltools==9.0 torch==2.15.0 'numpy<=2.3.5'
uv venv --python 3.12 ~/detect/venv-rfdetr
uv pip install --python ~/detect/venv-rfdetr/bin/python 'rfdetr[coreml]==1.13.2' coremltools==9.0 torch==2.15.0 opencv-python-headless
```

Ultralytics' package sends anonymous usage data unless you turn it off, which the first line below does. Its `imgsz` is height, then width. The TorchScript file is a copy of the PyTorch original, for the script to compare with:

```
cd ~/detect
venv-ultralytics/bin/yolo settings sync=False
venv-ultralytics/bin/yolo export model=yolo26s.pt format=coreml imgsz=384,640 quantize=16
venv-ultralytics/bin/yolo export model=yolo26s.pt format=torchscript imgsz=384,640
cd -
```

Then, from this example's `python` folder, save what the originals find and run the Core ML copies:

```
PHOTO=~/detect/YOLOX/assets/dog.jpg
~/detect/venv-ultralytics/bin/python compare_detectors.py --photo $PHOTO --reference ~/detect/yolo26s.json --torchscript ~/detect/yolo26s.torchscript
~/detect/venv-rfdetr/bin/python compare_detectors.py --photo $PHOTO --export-rfdetr ~/detect
python compare_detectors.py --photo $PHOTO --package ~/detect/yolo26s.mlpackage --reference ~/detect/yolo26s.json --units CPU_AND_NE
python compare_detectors.py --photo $PHOTO --package ~/detect/rfdetr_nano_fp16.mlpackage --reference ~/detect/rfdetr_nano.json --units CPU_AND_GPU --fps 125
```

### Top speed

All in one session, apart from the YOLOX table above. Two 10-second runs each, in frames per second:

| Model, 16-bit | Neural Engine | GPU |
|---|---:|---:|
| YOLOX-S, original | 150, 145 | 300, 295 |
| YOLOX-S, small pools | 549, 551 | not run |
| YOLO26n | 854, 840 | 471, 453 |
| YOLO26s | 484, 483 | 322, 321 |
| RF-DETR Nano | 105, 105 | 178, 179 |
| RF-DETR Nano, rewritten for the Neural Engine | 136, 137 | not run |

The last row is an option in RF-DETR's own exporter. It keeps the weights and replaces the steps that suit the Neural Engine badly.

Use 16-bit for RF-DETR. At 32-bit it ran at 78 frames/s on the GPU, less than half as fast, and it found the same objects. That isn't true of every chip: Roboflow measured the 16-bit version slower on one.

Every object the PyTorch originals found was matched, in every run. YOLO26s also reported one extra box on the GPU and three on the Neural Engine. They're probably ties between two labels. In one frame, PyTorch scored the truck 0.468 as a car and 0.457 as a truck, and a tiny rounding difference can tip that.

### Holding a fixed rate

Two 30-second runs each, as before. RF-DETR also ran at lower rates:

| Model | Unit | Frames/s | Dropped | 99% within | Power |
|---|---|---:|---:|---:|---:|
| YOLOX-S, small pools | Neural Engine | 150 | 0, 0 | 6.9, 7.1 ms | 0.8, 0.9 W |
| YOLO26n | Neural Engine | 150 | 0, 0 | 6.1, 6.0 ms | 0.5, 0.4 W |
| YOLO26n | GPU | 150 | 434, 501 | 28.4, 28.4 ms | 2.0, 1.8 W |
| YOLO26s | Neural Engine | 150 | 0, 0 | 7.6, 7.3 ms | 0.9, 0.9 W |
| YOLO26s | GPU | 150 | 40, 81 | 26.6, 27.2 ms | 3.5, 3.7 W |
| RF-DETR Nano | GPU | 150 | 0, 0 | 6.3, 7.2 ms | 14.4, 14.8 W |
| RF-DETR Nano | GPU | 125 | 0, 0 | 7.9, 8.0 ms | 8.7, 8.8 W |
| RF-DETR Nano | GPU | 95 | 0, 0 | 9.7, 9.3 ms | 5.6, 5.5 W |
| RF-DETR Nano, rewritten | Neural Engine | 95 | 0, 0 | 12.7, 12.5 ms | 3.1, 3.1 W |

Over five minutes:

| Model | Unit | Frames/s | Dropped | 99% within | Worst | Power |
|---|---|---:|---:|---:|---:|---:|
| YOLO26n | Neural Engine | 150 | 0 of 45,000 | 6.4 ms | 16.9 ms | 0.6 W |
| YOLO26s | Neural Engine | 150 | 7 of 45,000 | 7.5 ms | 69.3 ms | 1.1 W |
| RF-DETR Nano | GPU | 125 | 0 of 37,500 | 11.0 ms | 23.3 ms | 9.4 W |

- The convolution models belong on the Neural Engine. Once YOLOX has its small pools, it and YOLO26s are close in speed and power there, and YOLO26s has the better published score.
- RF-DETR Nano is the other way round. It's faster on the GPU, and it needs about 16 times the power of YOLO26s to hold 150 frames/s.
- RF-DETR has the smallest margin here, 1.2 times the rate it needs, and it dropped nothing. YOLO26n on the GPU has three times, and it dropped about 10%. So top speed alone doesn't tell you what will hold. Test at the rate you'll run.
- YOLO26 can also be exported with `nms=False`, which leaves no duplicate boxes to remove. It was 3% to 7% slower on the Neural Engine, where some of the extra steps were planned on the CPU. On the GPU, the small model's top speed jumped between 168 and 474 frames/s over five runs, for reasons that weren't traced. The default export was the better choice here.

## The same detectors in Core AI

All three also convert to Core AI, and on macOS 27.3 nearly every operation was planned on the Neural Engine when asked. Each time is the median over a 10-second run. Most settings ran twice, and the higher figure is shown. Both frameworks ran 16-bit models:

| Model | Unit | Model alone, Core AI | Model alone, Core ML | Whole step in Core AI |
|---|---|---:|---:|---:|
| YOLOX-S, small pools | Neural Engine | 1.54 ms | 1.58 ms | 242 frames/s |
| YOLO26n | Neural Engine | 0.99 ms | 0.92 ms | 279 |
| YOLO26s | Neural Engine | 1.78 ms | 1.80 ms | 232 |
| RF-DETR Nano | Neural Engine | 14.76 ms | 9.03 ms | 61 |
| YOLOX-S, small pools | GPU | 3.07 ms | 2.78 ms | 174 |
| YOLO26n | GPU | 2.79 ms | 1.84 ms | 184 |
| YOLO26s | GPU | 3.29 ms | 2.73 ms | 170 |
| RF-DETR Nano | GPU | 6.31 ms | 5.14 ms | 125 |

- On the Neural Engine, the convolution models run about as fast in Core AI as in Core ML. On the GPU, Core ML was faster with all four.
- From Python, the convolution models ran at less than half of Core ML's rate on the Neural Engine, because of what happens before the model starts. Each frame has to be copied into Core AI's own array, and that took 2.0 to 2.3 ms at 640 × 384. Core ML takes an image directly. A Swift app might avoid that copy, but that wasn't tested.
- YOLOX's large pools cost time here too. Core AI planned three operations on the GPU with the original and one with small pools, and the model's time fell from 3.0 to 1.5 ms.
- RF-DETR on Core AI's Neural Engine matched 39 of its 41 objects. Every other setting matched them all. RF-DETR's exporter has no Neural Engine rewrite for Core AI.

So for a detector driven from Python, use Core ML. Core AI wasn't run at a fixed rate, so there are no power figures for it at 150 frames/s.

To repeat it, export in an environment of its own and give `compare_detectors.py` the `.aimodel` file:

```
uv venv --python 3.12 ~/detect/venv-coreai
uv pip install --python ~/detect/venv-coreai/bin/python rfdetr==1.13.2 ultralytics==8.4.244 coreai-torch==0.4.4 coreai-core==1.0.0 torch==2.13.0 loguru tabulate psutil pycocotools opencv-python-headless
~/detect/venv-coreai/bin/python compare_detectors.py --photo $PHOTO --export-yolox ~/detect/coreai --yolox ~/detect/YOLOX
~/detect/venv-coreai/bin/python compare_detectors.py --photo $PHOTO --export-rfdetr ~/detect/coreai --to coreai
~/detect/venv-coreai/bin/python compare_detectors.py --photo $PHOTO --package ~/detect/coreai/rfdetr_nano_fp16.aimodel --reference ~/detect/coreai/rfdetr_nano.json --units CPU_AND_GPU --fps 0 --seconds 10
```

For YOLO26, run the same `yolo export` from this environment, with `format=coreai`.

## The same detector in Swift

An app would do this in Swift. The package in [`swift`](swift/) loads the Core ML model that `detect_stream.py` converted. It uses the same clock, the same buffer and the same check against the PyTorch original. Its frames are `CVPixelBuffer`s in BGRA, a format an app can ask the camera for, and each one is shrunk straight into the model's input image.

It needs Xcode. From the `swift` folder:

```
swift build -c release
.build/release/DetectStream --package ~/detect/yolox_s_640x384_small_pools.mlpackage --photo ~/detect/YOLOX/assets/dog.jpg --units CPU_AND_NE
.build/release/DetectStream --package ~/detect/yolox_s_640x384_small_pools.mlpackage --photo ~/detect/YOLOX/assets/dog.jpg --units CPU_AND_NE --fps 0 --seconds 10
```

It prints Core ML's plan first, so you can see whether you got the unit you asked for.

Both languages ran in one session, twice each, with the order reversed the second time. The model is YOLOX-S at 640 × 384 with small pools. The fixed-rate runs lasted 30 seconds at 150 frames/s:

| Unit | Language | Top speed, frames/s | Dropped | 99% within | Worst | Power at 150 frames/s |
|---|---|---:|---:|---:|---:|---:|
| Neural Engine | Python | 553, 552 | 0, 0 | 7.0, 7.1 ms | 9.5 ms | 0.9, 0.9 W |
| Neural Engine | Swift | 687, 685 | 0, 0 | 5.4, 5.3 ms | 8.3 ms | 0.7, 0.7 W |
| GPU | Python | 325, 323 | 1, 1 | 8.3, 8.4 ms | 29.0 ms | 4.1, 3.9 W |
| GPU | Swift | 371, 369 | 0, 0 | 7.0, 7.0 ms | 21.6 ms | 3.9, 3.6 W |

- Swift's top speed was 24% higher on the Neural Engine and 14% higher on the GPU. In one run each, Tiny at 416 × 256 reached 1,721 frames/s on the Neural Engine, against 1,259 from Python.
- The power it saved on the Neural Engine was nearly all CPU: 0.1 W, against 0.3 W from Python.
- Every object in the PyTorch reference was matched, on both units. Swift also reported one box beyond those 44. The Python script doesn't count extras.
- Swift alone isn't what makes it faster. The first version here shrank the frames with Accelerate's `vImageScale`. It reached 540 frames/s on the Neural Engine, slightly behind Python in the same session, and drew 1.3 W at 150 frames/s. That function makes a smoother picture than YOLOX needs, and the shrinking took 2.6 ms a frame. The plain bilinear version in [`Resize.swift`](swift/Sources/DetectStream/Resize.swift) took 0.5 ms.
- A test has to use the same pictures. That first version also enlarged the test photo with `vImageScale`, and it matched only 40 of the 44 objects. The detector was fine, but its frames weren't quite the ones PyTorch had seen.

No real camera was involved, so its own delays aren't in these figures. Many cameras send a YUV format unless you ask for BGRA, and converting it wasn't tested.

## Recommendation

- Start with YOLOX-S at 640 × 384 on the Neural Engine, with small pools. It has 3.7 times the speed it needs, it dropped no frames in five minutes, and it drew 0.8 W. The licence is simple, and the GPU stays free.
- If the AGPL or a paid licence suits you, use YOLO26s on the Neural Engine. Speed and power are close to YOLOX-S, and its published accuracy is clearly higher.
- If you want that accuracy under Apache 2.0, use RF-DETR Nano on the GPU, at 16-bit. Plan for about 9 W at 125 frames/s. If 95 is enough, the rewritten version on the Neural Engine needs about 3 W.
- Match the model's input to the shape of your camera before you try a smaller model. It's free speed, unless the model expects a squashed frame, as RF-DETR does.
- Check the plan of any model you convert. One step on the wrong unit can cost more than choosing the wrong model.
- Test at your camera's own rate, for minutes, and look at the slowest 1% of delays. Neither the top speed nor the average will show you the problem.
- In an app, write this part in Swift. The camera gives you a `CVPixelBuffer`, and Core ML can take one directly, so you skip the copies that Python makes. On the Neural Engine, [that gave](#the-same-detector-in-swift) 24% more top speed and shorter delays, and less CPU power at 150 frames/s. Time your resize step, because a slow one can use all of that up.
- macOS isn't a real-time system. One stall here lasted 69 ms. If a late result could hurt someone or break a machine, this isn't the right tool for that part of the job.

## Your own objects

COCO's 80 classes won't include your parts or your defects. For those, fine-tune the same model on your own labelled pictures. The YOLOX repository has a guide to [training on custom data](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/docs/train_custom_data.md).

Changing the classes only changes the size of one small output layer at each scale, so the speeds above should hold. Accuracy is a separate question, and it depends on your pictures. Take them with the real camera, the real light and the real motion blur. That step wasn't tested for this book.

## Sources

- Ge and others, [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430), and the [YOLOX repository](https://github.com/Megvii-BaseDetection/YOLOX).
- Ultralytics, [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26), and the package source and README of ultralytics 8.4.244.
- Roboflow, [RF-DETR repository](https://github.com/roboflow/rf-detr) and [export documentation](https://rfdetr.roboflow.com/latest/exports/), and the package source and README of rfdetr 1.13.2.
- The [COCO dataset](https://cocodataset.org/).
