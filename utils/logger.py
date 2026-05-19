import datetime  # Python's built-in module for working with dates and times

def log(message, level='INFO'):
    '''
    Print a message with a timestamp and level label.
    
    Arguments:
        message (str): The text you want to print
        level (str):   'INFO', 'WARNING', or 'ERROR'
    '''
    # Get the current time and format it as HH:MM:SS
    timestamp = datetime.datetime.now().strftime('%H:%M:%S')
    
    # Choose a symbol based on the level
    symbols = {'INFO': '✅', 'WARNING': '⚠️ ', 'ERROR': '❌'}
    symbol = symbols.get(level, 'ℹ️ ')
    
    # Print the formatted message
    print(f'[{timestamp}] {symbol} {level}: {message}')


# ── HOW TO USE THIS ──
# Import it in other files like this:
#   from utils.logger import log
# Then use it like this:
#   log('Starting training round 1')
#   log('API call failed', level='WARNING'
