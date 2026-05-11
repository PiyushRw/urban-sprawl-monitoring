# System Architecture

```mermaid
flowchart LR
    A["Indian city AOIs<br/>Bengaluru, Delhi NCR, Hyderabad, Pune, Ahmedabad, Chennai"] --> B["GEE acquisition<br/>Sentinel-2, Dynamic World, Landsat"]
    B --> C["Preprocessing<br/>cloud filtering, compositing, remapping, normalization, tiling"]
    C --> D["Model comparison<br/>Attention U-Net vs DeepLabV3+ Lite"]
    D --> E["Semantic masks<br/>urban, vegetation, water, barren"]
    E --> F["Temporal change detection<br/>built-up gain and edge expansion"]
    F --> G["Forecasting and scoring<br/>risk map, severity score, heat proxy"]
    G --> H["Outputs<br/>GeoTIFF, arrays, metrics, reports"]
    H --> I["Streamlit dashboard<br/>timeline and city ranking"]
    H --> J["FastAPI service<br/>prediction and comparison endpoints"]
```

## Training and Inference Flow

```mermaid
sequenceDiagram
    participant Planner
    participant Dashboard
    participant Pipeline
    participant Model
    participant GIS
    Planner->>Dashboard: Select Indian city and year
    Dashboard->>Pipeline: Run temporal segmentation workflow
    Pipeline->>Model: Predict land-use class per pixel
    Model-->>Pipeline: Class masks
    Pipeline->>Pipeline: Compute expansion, density, risk, severity
    Pipeline->>GIS: Save GIS-ready outputs
    Pipeline-->>Dashboard: Maps, metrics, ranking
```

## Model Comparison

```mermaid
flowchart TB
    X["Image tiles<br/>RGB, NIR, optional SWIR"] --> A["Attention U-Net"]
    X --> B["DeepLabV3+ Lite"]
    A --> C["Validation metrics"]
    B --> C
    C --> D["Best checkpoint<br/>models/*.pt"]
    D --> E["Dashboard/API inference"]
```
