import sqlite3
import logging

def clear_cache():
    try:
        conn = sqlite3.connect('stock_data.db')
        cursor = conn.cursor()
        cursor.execute("DELETE FROM tushare_cache WHERE api_name='stock_basic'")
        print(f"Deleted {cursor.rowcount} rows from stock_basic cache.")
        conn.commit()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == '__main__':
    clear_cache()
