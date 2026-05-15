# retailer_ai

Store-level analytics app scaffold built from your current `inventory_ai` flow.

## Folder Structure

```
retailer_ai/
  app.py
  requirements.txt
  README.md
  business/
    abc_xyz.py
    buffer.py
    trends.py
  data/
    loader.py
  features/
    feature_engineering.py
  models/
    benchmark.py
  ui/
    forecast_ui.py
    classification_ui.py
```

## Expected Input File

Place your dataset as:

`retailer_wise_product_sale.csv`

Required columns:

- `date`
- `store_name`
- `user_id`
- `sale_quantity`
- `sale_value`
- `pts`
- `final_ptr`
- `store_is_active` (`Y`/`N`)
- `product_is_active` (`Y`/`N`)

Optional but supported:

- `product_name` (used in trend product tables inside a selected store)
- `available_quantity`
- `season`

## Active Filters Applied

Loader keeps only rows where:

- `store_is_active == 'Y'`

and includes all products under those active stores (even if `product_is_active != 'Y'`).

## Run

```bash
streamlit run app.py
```

## Docker
`ash
docker build -t retailer-ai .
docker run --env-file .env -p 8501:8501 retailer-ai
` 

