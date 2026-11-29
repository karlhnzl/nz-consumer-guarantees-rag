import unittest
from colorama import Fore, Style
from cli import colour_text

class ColourTests(unittest.TestCase):
    def test_colour_and_reset_for_terminal(self):
        self.assertEqual(colour_text('You: ', Fore.LIGHTCYAN_EX, True), Fore.LIGHTCYAN_EX + 'You: ' + Style.RESET_ALL)
        self.assertEqual(colour_text('Assistant: hello', Fore.LIGHTYELLOW_EX, True), Fore.LIGHTYELLOW_EX + 'Assistant: hello' + Style.RESET_ALL)

    def test_redirected_output_is_plain(self):
        self.assertEqual(colour_text('Assistant: hello', Fore.LIGHTYELLOW_EX, False), 'Assistant: hello')

if __name__ == '__main__':
    unittest.main()
