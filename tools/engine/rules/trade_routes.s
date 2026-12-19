# The start of a player's turn: a city's trade routes are searched once, not once per trader in it.
#
# For each trader that stands in a city, the game searches the way from that city to every city in the world, about 0.1
# seconds. The result belongs to the city. With two or three traders in one city it did the same two or three times in a
# row; nothing happens in between.
#
# The number of this round over the player's units is in gs:[130] (TEB.UserReserved, see path_back.s).
# DATA (see path_tiles.s): at 8 the last number, at 90000 256 entries: city, number. At 10 the number of the thread that
# works out the turns: the launcher asks Windows to keep it on one core (launcher/RulesThread.cs).

at 33CD90 40534883EC20

    movabs rax,DATA
    mov edx,1
    lock xadd [rax+8],edx
    inc edx
    mov gs:[0x130],rdx
    mov edx,gs:[0x48]                    # this thread's number, for the launcher
    mov [rax+0x10],edx
    push rbx                             # the original instructions
    sub rsp,0x20
    jmp {33CD96}

# rcx: the routes, rdx: the city (player, kind, number)

call 39197F 3882C0

    mov r8,[rdx]
    mov rax,r8
    shr rax,32
    add eax,r8d
    movzx eax,al
    shl eax,4
    movabs r9,DATA
    lea r9,[r9+rax+0x90000]
    mov rax,gs:[0x130]
    cmp [r9],r8
    mov [r9],r8
    jne 1f
    cmp [r9+8],rax
    je 2f                                # done in this round
1:  mov [r9+8],rax
    jmp {3882C0}                         # the original function
2:  ret
