// CryptoML Dashboard - Specific JavaScript for dashboard functionality

document.addEventListener('DOMContentLoaded', function() {
    console.log('Dashboard JavaScript loaded');
    
    // Auto-refresh portfolio data every 30 seconds
    setInterval(function() {
        if (window.app) {
            window.app.loadPortfolioStatus();
        }
    }, 30000);
    
    // Auto-refresh market data every 60 seconds
    setInterval(function() {
        if (window.app) {
            window.app.loadMarketData();
        }
    }, 60000);
});

// Dashboard-specific utility functions
function formatCurrency(value) {
    if (value === null || value === undefined) return '$0.00';
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    }).format(value);
}

function formatPercentage(value) {
    if (value === null || value === undefined) return '0.00%';
    return (value * 100).toFixed(2) + '%';
}

// Chart refresh function
function refreshChart() {
    if (window.app) {
        window.app.loadChart();
    }
}

// Market data refresh function  
function refreshMarketData() {
    if (window.app) {
        window.app.loadMarketData();
    }
}

console.log('Dashboard utilities loaded');