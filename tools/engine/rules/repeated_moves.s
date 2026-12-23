# AI: a move order that the next order for the same unit replaces is left out, if the unit cannot move any more.
#
# To explore tribal villages the AI orders one unit to EVERY village on the map, up to 80 orders in a row. Each
# new order throws away the one before, so only the last has an effect once the unit is out of moves. But every one
# searches a path across the map first, which took up to half of the computing time of a turn.
#
# A unit that has made its move this turn and has a little movement left gets the same treatment ("has moved", the byte
# the game's path search uses itself: +198 of the unit's copy for searches, +BB8 of the unit). Before, each of these
# orders could take it one more step towards another village, back and forth, and most only searched: a step onto the
# sea costs more than what is left. That was 5 of 12 seconds of path searches per turn. This is the one change here
# that the game can tell: such a unit now stays where its first order brought it, with the last order as before.
#
# rbp: the order's parameters, r15: the order, r12: the list, r14: the unit
# An order takes 60h bytes: 0 unit, 8 "nearest unit", 10 command, 38 operation, 58/59 options.

at 4BB1F2 837D28FF0F84C4000000

    cmp dword ptr [rbp+0x28],0x13        # a move order ...
    jne 9f
    cmp dword ptr [rbp],-1               # ... and nothing else
    jne 9f
    mov rax,[r14+0xbb8]
    test rax,rax
    jz 5f
    cmp byte ptr [rax+0x198],0           # has moved
    jne 3f
5:  mov eax,[r14+0x4f0]                  # the unit's moves, 256 is one movement point
    cmp eax,64                           # less than the cheapest step in the game (railroad)
    jl 3f
    cmp eax,256                          # without a road on its own tile every step costs at least 1 point
    jge 9f
    mov rcx,[rip+{B8AA68}]               # the game
    mov rcx,[rcx+0x248]                  # its map
    mov r8d,[rcx+0x28]                   # width
    mov edx,[r14+0xf8]                   # x
    mov eax,[r14+0xfc]                   # y
    imul eax,r8d
    add eax,edx
    lea rax,[rax+rax*4]
    shl rax,4
    add rax,[rcx+0x1a8]                  # the unit's tile
    cmp byte ptr [rax+0x47],0xff         # no road
    je 3f
    cmp dword ptr [r14+0x4f0],128        # on a road only a railroad costs less than half a point
    jge 9f
    test edx,edx                         # the edges of the map are left alone
    jle 9f
    inc edx
    cmp edx,r8d
    jge 9f
    mov edx,[r14+0xfc]
    test edx,edx
    jle 9f
    inc edx
    cmp edx,[rcx+0x2c]                   # height
    jge 9f
    shl r8,4
    lea r8,[r8+r8*4]                     # one row of tiles
    sub rax,r8
    mov edx,3
4:  cmp byte ptr [rax-0x50+0x47],4       # a railroad on or next to the unit's tile
    je 9f
    cmp byte ptr [rax+0x47],4
    je 9f
    cmp byte ptr [rax+0x50+0x47],4
    je 9f
    add rax,r8
    dec edx
    jnz 4b
3:  mov eax,[r12+0x10]                   # end of the list
    lea rax,[rax+rax*2]
    shl rax,5
    add rax,[r12]
    mov edx,[r15]
    lea rcx,[r15+0x60]
1:  cmp rcx,rax                          # the next order for this unit ...
    jae 9f
    cmp [rcx],edx
    je 2f
    add rcx,0x60
    jmp 1b
2:  cmp dword ptr [rcx+0x38],0x13        # ... must be of the same kind
    jne 9f
    cmp dword ptr [rcx+0x10],-1
    jne 9f
    mov al,[r15+8]
    cmp al,[rcx+8]
    jne 9f
    mov eax,[r15+0x58]
    cmp ax,[rcx+0x58]
    jne 9f
    jmp {4BB3A0}                         # on with the list
9:  cmp dword ptr [rbp+0x28],-1          # the original instructions
    je {4BB2C0}
    jmp {4BB1FC}
