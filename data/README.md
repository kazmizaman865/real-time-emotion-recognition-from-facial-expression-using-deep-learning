# Dataset directory

Download FER2013 separately and arrange the images using the seven lowercase class names shown below. Dataset files are excluded from Git by the root `.gitignore`.

```text
data/fer2013/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/                 # used as validation by the default training command
    └── <same seven class folders>
```

Use images that you are permitted to use for your intended purpose. See the root README for setup, training, and evaluation guidance.
