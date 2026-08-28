import matplotlib.pyplot as plt
from data_fetcher import get_historical_prices
from cointegration_engine import calculate_hedge_ratio, calculate_spread, test_cointegration, generate_signals

def main():
    # 1. Define Parameters
    TICKER_1 = "V"
    TICKER_2 = "MA"
    START = "2018-01-01"
    END = "2023-01-01"
    LOOKBACK_WINDOW = 20

    # 2. Get Data
    data = get_historical_prices(TICKER_1, TICKER_2, START, END)

    # 3. Econ Math & Cointegration Test
    hedge_ratio = calculate_hedge_ratio(data[TICKER_1], data[TICKER_2])
    spread = calculate_spread(data[TICKER_1], data[TICKER_2], hedge_ratio)
    is_cointegrated, p_val = test_cointegration(spread)

    print("-" * 30)
    print(f"Hedge Ratio ({TICKER_1}/{TICKER_2}): {hedge_ratio:.4f}")
    print(f"ADF p-value: {p_val:.5f}")
    if is_cointegrated:
        print("✅ RESULT: Pair is COINTEGRATED. Strategy is viable.")
    else:
        print("❌ RESULT: Pair is NOT cointegrated. (Still plotting for educational purposes)")
    print("-" * 30)

    # 4. Generate Trading Signals
    signals = generate_signals(spread, window=LOOKBACK_WINDOW)

    # 5. Plotting for LinkedIn
    plt.figure(figsize=(14, 7))
    plt.plot(signals['z_score'], label='Z-Score of Spread', color='blue', alpha=0.6)
    plt.axhline(2.0, color='red', linestyle='--', linewidth=1.5, label='Short Threshold (Z > 2)')
    plt.axhline(-2.0, color='green', linestyle='--', linewidth=1.5, label='Long Threshold (Z < -2)')
    plt.axhline(0, color='black', linestyle='-', linewidth=1, label='Mean (Z = 0)')
    plt.axhline(0.5, color='grey', linestyle=':', alpha=0.5)
    plt.axhline(-0.5, color='grey', linestyle=':', alpha=0.5, label='Exit Zones')

    # Plot entry signals as scatter points
    long_signals = signals[signals['signal'] == 1]
    short_signals = signals[signals['signal'] == -1]
    plt.scatter(long_signals.index, long_signals['z_score'], marker='^', color='green', s=120, zorder=5, label='BUY SPREAD')
    plt.scatter(short_signals.index, short_signals['z_score'], marker='v', color='red', s=120, zorder=5, label='SELL SPREAD')

    plt.title(f'Statistical Arbitrage Signals: {TICKER_1} vs {TICKER_2}', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Z-Score', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Save the chart in high resolution for LinkedIn/Canva
    plt.savefig('pairs_trading_chart.png', dpi=300, bbox_inches='tight')
    print("Chart saved as 'pairs_trading_chart.png'")
    plt.show()

if __name__ == "__main__":
    main()