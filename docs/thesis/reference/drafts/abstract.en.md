# OmniTrain: An AutoML Platform for Training, Evaluating and Exporting Deep Learning Models Without Hand-Written Configuration

**Abstract**

Deep learning is now applied to images, text, audio and tabular data in many fields, yet building a working model remains difficult for non-specialists. It requires writing framework-specific configuration, preparing and splitting datasets reproducibly, tracking experiments, and converting the trained model into a deployable form. Existing tools usually cover only part of this workflow or depend on paid cloud services, leaving students, researchers and small teams without a self-hosted environment for the whole process.

This project aims to design and implement OmniTrain, a web-based AutoML platform that takes a user from raw data to a deployable model without hand-written configuration. It must support vision, text, audio and tabular data, keep every experiment reproducible, and be easy to extend with new tasks, training frameworks and export targets.

OmniTrain uses Ludwig, a declarative deep learning framework, as its training engine. A React web application talks to a single FastAPI service backed by PostgreSQL and an S3-compatible object store, all orchestrated by .NET Aspire. A task registry is the single source of truth for the interface, dataset schema and Ludwig configuration, while trainer backends, export formats, preprocessing and augmentation are plugins. Data is frozen into immutable snapshots, long-running work goes through a database-backed job queue, and training metrics stream to the browser live. Users can also train on their own models from the Hugging Face Hub or uploaded weights, after safety validation.

The result is a working platform covering the whole workflow: uploading and labelling data, building snapshots with preprocessing and augmentation, training and hyperparameter sweeps with live metrics, inference, and administration. Trained models can be exported as ONNX or PyTorch artifacts, as source-code devkits for Python, TypeScript, C# and Java, or as Progressive Web and Flutter apps that run inference on the user's own device. Each export includes a golden sample for checking its output against the platform's predictions.

In conclusion, combining a declarative training framework with a registry-driven, plugin-based architecture can substantially reduce the effort needed to go from data to a deployed model while keeping experiments reproducible and the system extensible. The current version runs as one process on one GPU; future work includes distributed training, preprocessing at inference time, more training backends, and an evaluation with real users.

**Keywords:** AutoML, deep learning, Ludwig, model export, reproducibility, web platform
