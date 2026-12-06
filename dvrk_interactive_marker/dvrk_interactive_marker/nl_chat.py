"""Egyszeru "chat" a terminalban: amit beirsz, az a /nl_command topicra megy,
a valasz a /nl_command/reply topicrol jon vissza.

    ros2 run dvrk_interactive_marker nl_chat
"""

import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class NlChat(Node):

    def __init__(self):
        super().__init__('nl_chat')
        self.pub = self.create_publisher(String, '/nl_command', 10)
        self.create_subscription(String, '/nl_command/reply', self._on_reply, 10)
        self.answered = threading.Event()

    def _on_reply(self, msg):
        print(f'\n robot> {msg.data}\n', flush=True)
        self.answered.set()


def main(args=None):
    rclpy.init(args=args)
    node = NlChat()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print('Irj utasitast a robotnak (pl. "vedd fel a gombot es tedd a celra").'
          ' Kilepes: Ctrl+C vagy "kilep".\n')
    try:
        while rclpy.ok():
            text = input('   te> ').strip()
            if text.lower() in ('kilep', 'exit', 'quit'):
                break
            if not text:
                continue
            node.answered.clear()
            node.pub.publish(String(data=text))
            print('        (gondolkodik...)', flush=True)
            node.answered.wait(timeout=300)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
