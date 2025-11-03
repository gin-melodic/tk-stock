# Smart Stock Selection System

An intelligent stock screening and monitoring system built with Python, integrating Tushare financial data API, Gradio web interface, and SQLite database caching.

## Features

- **Intelligent Stock Screening**: Screen A-share stocks based on multiple financial indicators:
  - Market capitalization percentile
  - PE ratio percentile
  - PB ratio percentile
  - 30-day decline percentile
  - Quality metrics including ROE and debt ratio

- **Real-time Monitoring**: Monitor selected stocks in real-time with live price updates
- **Interactive Dashboard**: Built with Gradio for easy interaction and visualization
- **K-line Charts**: View detailed K-line charts for individual stocks
- **Data Caching**: SQLite database caching to reduce API calls and improve performance

## Architecture

```
smart-stock-selection/
├── main.py              # Console application entry point
├── web_app.py           # Web application with Gradio interface
├── services/
│   ├── core_logic.py    # Core business logic
│   └── tushare_service.py # Tushare API wrapper
├── database/
│   └── db_manager.py    # Database operations
└── utils/
    └── stock_analyzer.py # Stock analysis utilities
```

## Prerequisites

- Python 3.7+
- Tushare Pro API token (free registration at [Tushare](https://tushare.pro/))
- Required Python packages:
  ```
  tushare
  pandas
  gradio
  plotly
  python-dotenv
  ```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd smart-stock-selection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root and add your Tushare token:
   ```
   TUSHARE_TOKEN=your_tushare_token_here
   ```

## Usage

### Web Application (Recommended)

Run the web interface:
```bash
python web_app.py
```

Access the application at `http://localhost:7860` in your browser.

#### Web Interface Features:

1. **Smart Stock Selection Tab**:
   - Adjust sliders to set screening criteria
   - Click "Start Selection" to screen stocks
   - View results in a table with key financial metrics

2. **Monitoring Tab**:
   - Set refresh interval for real-time data
   - Start/stop monitoring of selected stocks
   - View real-time price updates
   - Click on any stock row to view its K-line chart

### Console Application

Run the console application:
```bash
python main.py [--listen]
```

Options:
- `--listen`: Enable real-time monitoring of selected stocks

## How It Works

1. **Stock Screening Process**:
   - Fetch latest trading date and daily basic data from Tushare
   - Calculate 30-day decline percentage for each stock
   - Apply percentile-based filters according to user settings
   - Perform quality filtering based on ROE and debt ratios
   - Enrich data with stock names and sector information
   - Cache results in SQLite database

2. **Real-time Monitoring**:
   - Fetch real-time quotes for selected stocks
   - Display key metrics including current price, changes, and volume
   - Update data at user-defined intervals

3. **Data Visualization**:
   - Interactive tables for stock screening results
   - K-line charts with price and volume subplots
   - Real-time countdown to next data refresh

## Technical Details

- Uses Tushare Pro API for financial data
- Implements local SQLite caching to minimize API usage
- Built with Gradio for responsive web interface
- Utilizes Plotly for interactive financial charts
- Modular design separating data access, business logic, and UI layers

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.