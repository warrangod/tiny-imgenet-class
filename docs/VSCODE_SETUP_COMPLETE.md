# VS Code + Jupyter + Docker Setup Complete! ✅

Your Docker environment now fully supports VS Code Jupyter integration.

## What Was Updated

### 1. Docker Configuration (docker-compose.yml)
✅ Updated Jupyter server to use **JupyterLab** with VS Code compatibility:
- Changed from `jupyter notebook` to `jupyter lab`
- Added `--ServerApp.allow_origin='*'` for remote connections
- Added `--ServerApp.base_url='/'` for proper routing
- Disabled authentication for localhost development

### 2. Python Dependencies (pyproject.toml)
✅ Added VS Code Jupyter support packages:
- `jupyterlab>=4.0.0` - Modern Jupyter interface
- `ipywidgets>=8.0.0` - Interactive widgets support

### 3. VS Code Configuration (.vscode/settings.json)
✅ Created workspace settings for optimal Jupyter experience:
- Remote Jupyter server configuration
- Python interpreter path (`/app/.venv/bin/python`)
- File watching exclusions for performance
- Auto-formatting and import organization
- Source path configuration (`src/`)

### 4. Documentation (CLAUDE.md)
✅ Updated with VS Code setup instructions
- Added step-by-step guide for connecting to remote Jupyter
- Reference to detailed VSCODE_JUPYTER_SETUP.md

## How to Use

### Step 1: Rebuild Docker Container
The dependencies were updated, so rebuild the container:

```bash
docker compose down
docker compose build
docker compose up -d
```

### Step 2: Install VS Code Extension
1. Open VS Code
2. Install **Jupyter** extension (Microsoft)
   - Press `Ctrl+Shift+X`
   - Search for "Jupyter"
   - Install the official extension

### Step 3: Connect to Jupyter Server
1. Open a notebook file in VS Code:
   ```
   notebooks/01_test_setup.ipynb
   ```

2. Click **"Select Kernel"** in the top-right corner

3. Choose **"Existing Jupyter Server"**

4. Enter the server URL:
   ```
   http://localhost:8888
   ```

5. Give it a display name:
   ```
   Tiny ImageNet Docker
   ```

6. VS Code will connect! 🎉

### Step 4: Start Coding
- All code execution happens inside Docker container
- Full GPU access (RTX 3080)
- Changes to notebooks are automatically saved to `./notebooks/`
- Changes to `.py` files in `./src/` are immediately available

## Testing the Setup

Run the test notebook to verify everything works:

1. Open `notebooks/01_test_setup.ipynb` in VS Code
2. Select the Docker Jupyter kernel
3. Run all cells (`Ctrl+Shift+Enter`)

The notebook will verify:
- ✅ TensorFlow GPU access
- ✅ Dataset loading from HuggingFace
- ✅ TF Dataset pipeline
- ✅ Data augmentation
- ✅ Visualization capabilities

## Workflow

```
┌─────────────────────────────────────────────────────┐
│  VS Code (on Host)                                  │
│  ┌────────────────────────────────────────────┐    │
│  │  Open: notebooks/01_test_setup.ipynb       │    │
│  │  Edit cells, run code, visualize results   │    │
│  └────────────────────────────────────────────┘    │
│                      ↓ HTTP                         │
│              http://localhost:8888                  │
│                      ↓                              │
└─────────────────────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│  Docker Container (tiny-imagenet-dev)               │
│  ┌────────────────────────────────────────────┐    │
│  │  JupyterLab Server (port 8888)             │    │
│  │  - Executes Python code                    │    │
│  │  - Access to GPU (RTX 3080)                │    │
│  │  - Virtual env: /app/.venv/bin/python      │    │
│  └────────────────────────────────────────────┘    │
│                      ↓                              │
│  ┌────────────────────────────────────────────┐    │
│  │  TensorFlow + GPU                          │    │
│  │  Dataset Pipeline                          │    │
│  │  Model Training                            │    │
│  └────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────┘
                       ↓
         Results displayed in VS Code
```

## Features

### Auto-Reload Python Modules
Add to notebook cells to auto-reload `src/` modules:
```python
%load_ext autoreload
%autoreload 2
```

### TensorBoard in Notebook
```python
%load_ext tensorboard
%tensorboard --logdir ./logs
```

### GPU Monitoring
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

## Troubleshooting

### Can't Connect to Jupyter Server?
```bash
# Check if container is running
docker compose ps

# Check Jupyter logs
docker compose logs tiny-imagenet-trainer

# Restart container
docker compose restart
```

### Kernel Keeps Dying?
```bash
# Check GPU memory
nvidia-smi

# Check container resources
docker stats tiny-imagenet-dev
```

### Package Not Found?
```bash
# Enter container and install
docker exec -it tiny-imagenet-dev bash
uv pip install package-name

# Or add to pyproject.toml and rebuild
```

## Next Steps

1. ✅ Environment is ready
2. 📊 Perform EDA in `notebooks/02_eda.ipynb`
3. 🏗️ Design model architecture
4. 🚀 Train model with GPU
5. 📈 Evaluate and iterate

Happy coding! 🎉
