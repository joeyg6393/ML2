// CryptoML Trading System - Main JavaScript Application

class CryptoMLApp {
    constructor() {
        this.socket = null;
        this.isConnected = false;
        this.portfolioData = {};
        this.marketData = {};
        this.subscribedSymbols = new Set();
        
        this.init();
    }
    
    init() {
        this.initSocket();
        this.setupEventListeners();
        this.loadInitialData();
        this.startPeriodicUpdates();
    }
    
    initSocket() {
        // Initialize Socket.IO connection
        this.socket = io();
        
        this.socket.on('connect', () => {
            console.log('Connected to WebSocket');
            this.isConnected = true;
            this.updateConnectionStatus(true);
        });
        
        this.socket.on('disconnect', () => {
            console.log('Disconnected from WebSocket');
            this.isConnected = false;
            this.updateConnectionStatus(false);
        });
        
        this.socket.on('portfolio_update', (data) => {
            this.handlePortfolioUpdate(data);
        });
        
        this.socket.on('market_update', (data) => {
            this.handleMarketUpdate(data);
        });
        
        this.socket.on('training_complete', (data) => {
            this.handleTrainingComplete(data);
        });
        
        this.socket.on('training_error', (data) => {
            this.handleTrainingError(data);
        });
        
        this.socket.on('backtest_complete', (data) => {
            this.handleBacktestComplete(data);
        });
        
        this.socket.on('backtest_error', (data) => {
            this.handleBacktestError(data);
        });
    }
    
    setupEventListeners() {
        // Trading mode change handler
        document.getElementById('trading-mode')?.addEventListener('change', (e) => {
            const warning = document.getElementById('live-trading-warning');
            if (e.target.value === 'live') {
                warning.style.display = 'block';
            } else {
                warning.style.display = 'none';
            }
        });
        
        // Market card click handlers
        document.querySelectorAll('.market-card').forEach(card => {
            card.addEventListener('click', (e) => {
                const symbol = card.dataset.symbol;
                this.selectSymbol(symbol);
            });
        });
        
        // Tab change handlers
        document.querySelectorAll('[data-bs-toggle="tab"]').forEach(tab => {
            tab.addEventListener('shown.bs.tab', (e) => {
                const targetId = e.target.getAttribute('data-bs-target').substring(1);
                this.handleTabChange(targetId);
            });
        });
        
        // Auto-set default dates
        this.setDefaultDates();
    }
    
    setDefaultDates() {
        const today = new Date();
        const sixMonthsAgo = new Date();
        sixMonthsAgo.setMonth(today.getMonth() - 6);
        
        const formatDate = (date) => date.toISOString().split('T')[0];
        
        // Set training dates
        const trainStartDate = document.getElementById('training-start-date');
        const trainEndDate = document.getElementById('training-end-date');
        if (trainStartDate) trainStartDate.value = formatDate(sixMonthsAgo);
        if (trainEndDate) trainEndDate.value = formatDate(today);
        
        // Set backtest dates
        const backtestStartDate = document.getElementById('backtest-start-date');
        const backtestEndDate = document.getElementById('backtest-end-date');
        if (backtestStartDate) backtestStartDate.value = formatDate(sixMonthsAgo);
        if (backtestEndDate) backtestEndDate.value = formatDate(today);
    }
    
    updateConnectionStatus(connected) {
        const statusElement = document.getElementById('connection-status');
        if (statusElement) {
            statusElement.innerHTML = connected
                ? '<i class="fas fa-circle text-success"></i> Connected'
                : '<i class="fas fa-circle text-danger"></i> Disconnected';
        }
    }
    
    loadInitialData() {
        this.loadPortfolioStatus();
        this.loadMarketData();
        this.loadChart();
        this.loadModelStatus();
        this.loadBacktestResults();
    }
    
    startPeriodicUpdates() {
        // Update portfolio status every 10 seconds
        setInterval(() => {
            this.loadPortfolioStatus();
        }, 10000);
        
        // Update server time every second
        setInterval(() => {
            document.getElementById('server-time').textContent = 
                new Date().toLocaleString();
        }, 1000);
    }
    
    async loadPortfolioStatus() {
        try {
            const response = await fetch('/api/portfolio/status');
            const data = await response.json();
            
            if (response.ok) {
                this.portfolioData = data;
                this.updatePortfolioDisplay(data);
            }
        } catch (error) {
            console.error('Error loading portfolio status:', error);
        }
    }
    
    updatePortfolioDisplay(data) {
        // Update main metrics
        document.getElementById('portfolio-value').textContent = 
            this.formatCurrency(data.portfolio_value);
        
        const dailyPnlElement = document.getElementById('daily-pnl');
        const dailyPnl = data.daily_pnl;
        dailyPnlElement.textContent = this.formatCurrency(dailyPnl);
        dailyPnlElement.className = dailyPnl >= 0 ? 'text-success mb-0' : 'text-danger mb-0';
        
        const unrealizedPnlElement = document.getElementById('unrealized-pnl');
        const unrealizedPnl = data.total_unrealized_pnl;
        unrealizedPnlElement.textContent = this.formatCurrency(unrealizedPnl);
        unrealizedPnlElement.className = unrealizedPnl >= 0 ? 'text-success mb-0' : 'text-danger mb-0';
        
        document.getElementById('positions-count').textContent = data.positions_count;
        
        // Update drawdown
        const drawdown = data.max_drawdown * 100;
        document.getElementById('max-drawdown').textContent = drawdown.toFixed(2) + '%';
        
        const drawdownBar = document.getElementById('drawdown-bar');
        drawdownBar.style.width = Math.min(drawdown, 100) + '%';
        drawdownBar.className = 'progress-bar ' + (drawdown > 10 ? 'bg-danger' : drawdown > 5 ? 'bg-warning' : 'bg-success');
        
        // Update trading buttons
        const startBtn = document.getElementById('start-trading-btn');
        const stopBtn = document.getElementById('stop-trading-btn');
        
        if (data.is_running) {
            startBtn.classList.add('d-none');
            stopBtn.classList.remove('d-none');
        } else {
            startBtn.classList.remove('d-none');
            stopBtn.classList.add('d-none');
        }
        
        // Update positions table
        this.updatePositionsTable(data.positions);
    }
    
    updatePositionsTable(positions) {
        const tbody = document.querySelector('#positions-table tbody');
        
        if (!positions || Object.keys(positions).length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No active positions</td></tr>';
            return;
        }
        
        let html = '';
        Object.entries(positions).forEach(([symbol, position]) => {
            const pnlClass = position.unrealized_pnl >= 0 ? 'text-success' : 'text-danger';
            const sideClass = position.side === 'buy' ? 'text-success' : 'text-danger';
            
            html += `
                <tr>
                    <td><strong>${symbol}</strong></td>
                    <td><span class="badge bg-${position.side === 'buy' ? 'success' : 'danger'}">${position.side.toUpperCase()}</span></td>
                    <td>${position.size.toFixed(6)}</td>
                    <td>${this.formatCurrency(position.entry_price)}</td>
                    <td>${this.formatCurrency(50000)}</td>
                    <td class="${pnlClass}">${this.formatCurrency(position.unrealized_pnl)}</td>
                    <td>${new Date(position.entry_time).toLocaleString()}</td>
                </tr>
            `;
        });
        
        tbody.innerHTML = html;
    }
    
    async loadMarketData() {
        // Load market data for displayed symbols
        const marketCards = document.querySelectorAll('.market-card');
        
        for (const card of marketCards) {
            const symbol = card.dataset.symbol;
            try {
                // Subscribe to real-time updates
                if (this.socket && !this.subscribedSymbols.has(symbol)) {
                    this.socket.emit('subscribe_symbol', { symbol });
                    this.subscribedSymbols.add(symbol);
                }
                
                // Load initial data (simulate for now)
                this.updateMarketCard(symbol, {
                    price: Math.random() * 100000,
                    change: (Math.random() - 0.5) * 10
                });
                
            } catch (error) {
                console.error(`Error loading market data for ${symbol}:`, error);
            }
        }
    }
    
    updateMarketCard(symbol, data) {
        const priceElement = document.getElementById(`price-${symbol}`);
        const changeElement = document.getElementById(`change-${symbol}`);
        
        if (priceElement) {
            priceElement.textContent = this.formatCurrency(data.price);
        }
        
        if (changeElement) {
            const change = data.change;
            changeElement.textContent = `${change > 0 ? '+' : ''}${change.toFixed(2)}%`;
            changeElement.className = 'change ' + (change >= 0 ? 'positive' : 'negative');
        }
    }
    
    async loadChart() {
        const symbolSelect = document.getElementById('chart-symbol');
        const symbol = symbolSelect ? symbolSelect.value : 'BTC-USD';
        
        try {
            const response = await fetch(`/api/market/chart/${symbol}?hours=24`);
            const data = await response.json();
            
            if (response.ok && data.chart) {
                const chartDiv = document.getElementById('price-chart');
                Plotly.newPlot(chartDiv, JSON.parse(data.chart).data, JSON.parse(data.chart).layout, {
                    responsive: true,
                    displayModeBar: false
                });
            } else {
                console.error('Error loading chart:', data.error);
            }
        } catch (error) {
            console.error('Error loading chart:', error);
        }
    }
    
    async loadModelStatus() {
        const statusDiv = document.getElementById('model-status');
        if (!statusDiv) return;
        
        statusDiv.innerHTML = '<div class="text-center"><i class="fas fa-spinner fa-spin"></i> Loading model status...</div>';
        
        // Simulate model status for now
        setTimeout(() => {
            statusDiv.innerHTML = `
                <div class="row">
                    <div class="col-md-6">
                        <h6>Model Training Status</h6>
                        <div class="alert alert-info">
                            <i class="fas fa-info-circle"></i> Models are ready for training.
                            Select parameters and click "Train Models" to begin.
                        </div>
                    </div>
                    <div class="col-md-6">
                        <h6>Recent Training Jobs</h6>
                        <small class="text-muted">No recent training jobs found.</small>
                    </div>
                </div>
            `;
        }, 1000);
    }
    
    async loadBacktestResults() {
        const resultsDiv = document.getElementById('backtest-results');
        if (!resultsDiv) return;
        
        resultsDiv.innerHTML = '<div class="text-center"><i class="fas fa-spinner fa-spin"></i> Loading backtest results...</div>';
        
        try {
            const response = await fetch('/api/backtest/results');
            const data = await response.json();
            
            if (response.ok && data.results && data.results.length > 0) {
                let html = '<div class="table-responsive"><table class="table table-hover"><thead><tr>';
                html += '<th>Strategy</th><th>Symbol</th><th>Period</th><th>Return</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Win Rate</th>';
                html += '</tr></thead><tbody>';
                
                data.results.forEach(result => {
                    const returnClass = result.total_return >= 0 ? 'text-success' : 'text-danger';
                    const sharpeClass = result.sharpe_ratio >= 1 ? 'text-success' : result.sharpe_ratio >= 0 ? 'text-warning' : 'text-danger';
                    
                    html += `<tr>
                        <td>${result.strategy_name}</td>
                        <td>${result.symbol}</td>
                        <td>${new Date(result.start_date).toLocaleDateString()} - ${new Date(result.end_date).toLocaleDateString()}</td>
                        <td class="${returnClass}">${(result.total_return * 100).toFixed(2)}%</td>
                        <td class="${sharpeClass}">${result.sharpe_ratio?.toFixed(2) || 'N/A'}</td>
                        <td class="text-danger">${(result.max_drawdown * 100).toFixed(2)}%</td>
                        <td>${result.total_trades}</td>
                        <td>${(result.win_rate * 100).toFixed(1)}%</td>
                    </tr>`;
                });
                
                html += '</tbody></table></div>';
                resultsDiv.innerHTML = html;
            } else {
                resultsDiv.innerHTML = '<div class="text-center text-muted">No backtest results available</div>';
            }
        } catch (error) {
            console.error('Error loading backtest results:', error);
            resultsDiv.innerHTML = '<div class="text-center text-danger">Error loading backtest results</div>';
        }
    }
    
    selectSymbol(symbol) {
        // Update chart symbol
        const symbolSelect = document.getElementById('chart-symbol');
        if (symbolSelect) {
            symbolSelect.value = symbol;
            this.loadChart();
        }
        
        // Switch to charts tab
        const chartsTab = document.getElementById('charts-tab');
        if (chartsTab) {
            chartsTab.click();
        }
    }
    
    handleTabChange(tabId) {
        switch (tabId) {
            case 'charts':
                // Reload chart when switching to charts tab
                setTimeout(() => this.loadChart(), 100);
                break;
            case 'models':
                this.loadModelStatus();
                break;
            case 'backtest':
                this.loadBacktestResults();
                break;
        }
    }
    
    handlePortfolioUpdate(data) {
        this.portfolioData = data;
        this.updatePortfolioDisplay(data);
    }
    
    handleMarketUpdate(data) {
        this.updateMarketCard(data.symbol, {
            price: parseFloat(data.price),
            change: 0 // Calculate change based on previous price
        });
    }
    
    handleTrainingComplete(data) {
        this.showNotification('success', `Model training completed for ${data.symbol}`);
        this.loadModelStatus(); // Refresh model status
    }
    
    handleTrainingError(data) {
        this.showNotification('danger', `Model training failed for ${data.symbol}: ${data.error}`);
    }
    
    handleBacktestComplete(data) {
        this.showNotification('success', `Backtest completed for ${data.symbol}`);
        this.loadBacktestResults(); // Refresh backtest results
    }
    
    handleBacktestError(data) {
        this.showNotification('danger', `Backtest failed for ${data.symbol}: ${data.error}`);
    }
    
    showNotification(type, message) {
        // Create and show Bootstrap alert
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
        alertDiv.innerHTML = `
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        
        // Insert at top of container
        const container = document.querySelector('.container-fluid');
        container.insertBefore(alertDiv, container.firstChild);
        
        // Auto-dismiss after 5 seconds
        setTimeout(() => {
            if (alertDiv.parentNode) {
                alertDiv.remove();
            }
        }, 5000);
    }
    
    formatCurrency(value) {
        if (value === null || value === undefined) return '$0.00';
        return new Intl.NumberFormat('en-US', {
            style: 'currency',
            currency: 'USD',
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        }).format(value);
    }
    
    formatPercentage(value) {
        if (value === null || value === undefined) return '0.00%';
        return (value * 100).toFixed(2) + '%';
    }
}

// Global functions for UI interactions
function showTradingModal() {
    const modal = new bootstrap.Modal(document.getElementById('tradingModal'));
    modal.show();
}

function showTrainingModal() {
    const modal = new bootstrap.Modal(document.getElementById('trainingModal'));
    modal.show();
}

function showBacktestModal() {
    const modal = new bootstrap.Modal(document.getElementById('backtestModal'));
    modal.show();
}

async function startTrading() {
    const mode = document.getElementById('trading-mode').value;
    const capital = document.getElementById('initial-capital').value;
    
    try {
        const response = await fetch('/api/trading/start', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                mode: mode,
                capital: parseFloat(capital)
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            app.showNotification('success', data.message);
            bootstrap.Modal.getInstance(document.getElementById('tradingModal')).hide();
        } else {
            app.showNotification('danger', data.error);
        }
    } catch (error) {
        app.showNotification('danger', 'Error starting trading: ' + error.message);
    }
}

async function stopTrading() {
    try {
        const response = await fetch('/api/trading/stop', {
            method: 'POST'
        });
        
        const data = await response.json();
        
        if (response.ok) {
            app.showNotification('success', data.message);
        } else {
            app.showNotification('danger', data.error);
        }
    } catch (error) {
        app.showNotification('danger', 'Error stopping trading: ' + error.message);
    }
}

async function startTraining() {
    const symbol = document.getElementById('training-symbol').value;
    const startDate = document.getElementById('training-start-date').value;
    const endDate = document.getElementById('training-end-date').value;
    
    const modelTypes = [];
    document.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => {
        modelTypes.push(cb.value);
    });
    
    if (modelTypes.length === 0) {
        app.showNotification('warning', 'Please select at least one model type');
        return;
    }
    
    try {
        const response = await fetch('/api/models/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                symbol: symbol,
                start_date: startDate,
                end_date: endDate,
                model_types: modelTypes
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            app.showNotification('success', data.message);
            bootstrap.Modal.getInstance(document.getElementById('trainingModal')).hide();
        } else {
            app.showNotification('danger', data.error);
        }
    } catch (error) {
        app.showNotification('danger', 'Error starting training: ' + error.message);
    }
}

async function startBacktest() {
    const symbol = document.getElementById('backtest-symbol').value;
    const startDate = document.getElementById('backtest-start-date').value;
    const endDate = document.getElementById('backtest-end-date').value;
    const capital = document.getElementById('backtest-capital').value;
    
    try {
        const response = await fetch('/api/backtest/run', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                symbol: symbol,
                start_date: startDate,
                end_date: endDate,
                initial_capital: parseFloat(capital)
            })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            app.showNotification('success', data.message);
            bootstrap.Modal.getInstance(document.getElementById('backtestModal')).hide();
        } else {
            app.showNotification('danger', data.error);
        }
    } catch (error) {
        app.showNotification('danger', 'Error starting backtest: ' + error.message);
    }
}

function loadChart() {
    if (window.app) {
        app.loadChart();
    }
}

// Initialize the application when DOM is loaded
let app;
document.addEventListener('DOMContentLoaded', function() {
    app = new CryptoMLApp();
});